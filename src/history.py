"""Do the main results depend on which players are recorded, or on where the study period starts?

The main dataset has no transfers for almost every player last seen in its competitions before 2023/24; `clean.py`
adds them from a second source. Here the main results are measured on five versions of the data:

    before    the main dataset alone, as published
    main      with the missing players of its player table added (the data of the report)
    everyone  with every player of the second source added, also those its player table does not list
    main_long the same as `main`, but over the seasons from 2009/10
    long      the same as `everyone`, but over the seasons from 2009/10

It also follows the spending of every league outside the Big-5 from 2009/10, to compare the Saudi surge with earlier
newcomers such as Russia.

    python src/history.py   -> tables/history_steps.csv, history_seasons.csv, history_headlines.csv,
                               history_gap.csv, history_overlap.csv, history_leagues.csv
"""
from __future__ import annotations

import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import panel  # noqa: E402
from clean import RAW, clean, club_table, load_raw  # noqa: E402
from exposure import club_changes, exposure_effect, sellers_to  # noqa: E402
from networks import ROOT, SEASONS  # noqa: E402

TAB = ROOT / "tables"
N_NULL = 100
LONG = list(range(2009, 2026))
EVENTS = {"Neymar": 2017, "Saudi": 2023}
VERSIONS = {"before": dict(fill=False), "main": dict(), "everyone": dict(everyone=True)}
RUNS = {"before": ("before", SEASONS), "main": ("main", SEASONS), "everyone": ("everyone", SEASONS),
        "main_long": ("main", LONG), "long": ("everyone", LONG)}


def active_clubs(d: pd.DataFrame, seasons: list[int]) -> set:
    """Clubs with a paid transfer in at least five of every six seasons (10 of 12, as in networks.balanced_panel)."""
    p = d[d.paid & d.season.isin(seasons)]
    a = pd.concat([p[["src", "season"]].set_axis(["c", "s"], axis=1), p[["dst", "season"]].set_axis(["c", "s"], axis=1)])
    n = a.drop_duplicates().groupby("c").size()
    return set(n[n >= round(len(seasons) * 10 / 12)].index)


def metrics(p: pd.DataFrame) -> pd.DataFrame:
    p = panel.add_units(p)
    return p.drop(columns=["network", "run"]).set_index("season").sort_index()


def steps(rows: pd.DataFrame) -> pd.DataFrame:
    """Size and rank of every step at both events in every version. The report's rule lets two of nine dates count as
    unusual; with more dates, the same share of them."""
    out = []
    for run, g in rows.groupby("run"):
        nets = {n: metrics(x) for n, x in g.groupby("network")}
        dates = len(nets["baseline"]) - 3
        top = round(dates * 2 / 9)
        for m in panel.MONEY + panel.TOPO:
            for e, t in EVENTS.items():
                r = {f"rank_{n}": panel.step_rank(x[m], t)[1] for n, x in nets.items()}
                same = len({np.sign(panel.step_change(x[m], t)) for x in nets.values()}) == 1
                pct = panel.step_pct(nets["baseline"], m, t)
                out.append({"run": run, "event": e, "metric": m, "dates": dates, "top": top, "pct": pct, **r,
                            "robust": bool(abs(pct) >= .05 and same and max(r.values()) <= top)})
    return pd.DataFrame(out)


def league_table(d: pd.DataFrame, league: pd.Series, seasons: list[int]) -> pd.DataFrame:
    """Per season and league: share of all fees paid, spending rank and fees paid and received across its border."""
    out = []
    for s in seasons:
        x = d[d.paid & d.season.eq(s)]
        sl, dl = x.src.map(league), x.dst.map(league)
        cross = sl.ne(dl) | sl.isna()
        paid, got, own = x[cross].groupby(dl[cross]).fee.sum(), x[cross].groupby(sl[cross]).fee.sum(), x.groupby(dl).fee.sum()
        t = pd.DataFrame({"paid_m": paid / 1e6, "received_m": got / 1e6, "share": own / x.fee.sum()}).fillna(0)
        t["rank"] = t.paid_m.rank(ascending=False, method="min").astype(int)
        out.append(t.rename_axis("league").reset_index().assign(season=s))
    t = pd.concat(out)
    return t.assign(sink=(t.paid_m - t.received_m) / (t.paid_m + t.received_m))


def gap(raw: dict, version: str) -> pd.DataFrame:
    """Share of players of playing age, worth at least EUR 5m at their peak, without any transfer."""
    p = raw["players"]
    born = pd.to_datetime(p.date_of_birth, errors="coerce").dt.year
    big, has = p.highest_market_value_in_eur >= 5e6, p.player_id.isin(set(raw["transfers"].player_id))
    k = {s: big & (p.last_season >= s) & (s - born).between(16, 40) for s in SEASONS}
    return pd.DataFrame([{"version": version, "season": s, "players": int(v.sum()), "missing": int((v & ~has).sum()),
                          "share": float((~has[v]).mean())} for s, v in k.items()]
                        + [{"version": version, "season": "old", "players": int((p.last_season < 2023).sum()),
                            "missing": int(((p.last_season < 2023) & ~has).sum()), "share": float((~has[p.last_season < 2023]).mean())},
                           {"version": version, "season": "all", "players": len(p), "missing": int((~has).sum()),
                            "share": float((~has).mean())},
                           {"version": version, "season": "peak20m", "players": int((p.highest_market_value_in_eur >= 20e6).sum()),
                            "missing": int(((p.highest_market_value_in_eur >= 20e6) & ~has).sum()),
                            "share": float((~has[p.highest_market_value_in_eur >= 20e6]).mean())}])


def overlap() -> pd.DataFrame:
    """How far the two sources agree on the paid moves of players that both contain, 2014/15 to 2024/25."""
    a = load_raw(fill=False)["transfers"]
    b = pd.read_csv(RAW / "transfer_history.csv", low_memory=False)
    k = ["player_id", "date", "from_club_id", "to_club_id"]
    a = a.assign(date=pd.to_datetime(a.transfer_date, errors="coerce"))[[*k, "transfer_fee"]]
    b = b.assign(date=pd.to_datetime(b.transfer_date, errors="coerce"), fee=pd.to_numeric(b.transfer_fee, errors="coerce"))
    b = b.rename(columns={"from_team_id": "from_club_id", "to_team_id": "to_club_id"})[[*k, "fee"]].drop_duplicates(k)
    a = a[a.date.between("2014-07-01", "2025-06-30") & (a.transfer_fee > 0) & a.player_id.isin(b.player_id)]
    m = a.merge(b, on=k, how="left", indicator=True)
    both = m[m._merge == "both"]
    return pd.DataFrame([{"paid_moves": len(a), "found": len(both) / len(a), "same_fee": (both.fee == both.transfer_fee).mean()}])


def load(version: str) -> tuple:
    raw = load_raw(**VERSIONS[version])
    return version, clean(raw=raw)[0], gap(raw, version)


if __name__ == "__main__":
    clubs = club_table()
    big5, saudi = set(clubs[clubs.group == "Big-5"].club_id), set(clubs[clubs.group == "Saudi"].club_id)
    league = clubs.set_index("club_id").league
    workers = min(int(os.environ.get("WORKERS", 10)), os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as ex:
        data, gaps = {}, []
        for v, d, g in ex.map(load, VERSIONS):
            data[v] = d
            gaps.append(g)
        jobs, names, heads = [], [], []
        for run, (v, seasons) in RUNS.items():
            d = data[v]
            for n, ids in {"baseline": None, "tracked": set(clubs.club_id), "balanced": active_clubs(d, seasons)}.items():
                x = d[d.paid] if ids is None else d[d.paid & d.src.isin(ids) & d.dst.isin(ids)]
                jobs += [(x[x.season == s], n, s, big5, N_NULL, "paid") for s in seasons]
                names += [run] * len(seasons)
            lg = league_table(d, league, [2023]).set_index("league")
            kept = exposure_effect(club_changes(d, league.to_dict(), 2023, drop=saudi), sellers_to(d, saudi, 2023)).loc["kept"]
            q = d[d.paid & d.season.isin(seasons)].groupby("season").size()
            heads.append({"run": run, "saudi_rank": int(lg["rank"]["SA1"]), "saudi_sink": lg.sink["SA1"], "kept": kept.effect,
                          "kept_low": kept.ci_low, "kept_high": kept.ci_high, "paid_2017": int(q[2017]),
                          "fees_2017_bn": d[d.paid & d.season.eq(2017)].fee.sum() / 1e9, "paid_first": int(q.iloc[0]),
                          "paid_last": int(q.iloc[-1])})
        rows = pd.DataFrame(list(ex.map(panel.season_row, jobs))).assign(run=names)
    steps(rows).round(6).to_csv(TAB / "history_steps.csv", index=False)
    rows[["run", "network", "season", "total_fees_bn", "non_big5_buyer_share", "recip_pairs", "links"]].round(6).to_csv(
        TAB / "history_seasons.csv", index=False)
    pd.DataFrame(heads).round(6).to_csv(TAB / "history_headlines.csv", index=False)
    overlap().round(6).to_csv(TAB / "history_overlap.csv", index=False)
    pd.concat(gaps).round(6).to_csv(TAB / "history_gap.csv", index=False)
    league_table(data["everyone"], league, LONG).round(6).to_csv(TAB / "history_leagues.csv", index=False)
