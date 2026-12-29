"""Would the money results change if undisclosed fees were not counted as unpaid?

A blank fee is an unknown fee, not a free transfer. In the main dataset the two are kept apart (blank against 0), and the
share of blanks falls over the study. In the second source, which supplies the missing players, 0 stands for both, so
`clean.py` makes all of its zeros unknown. The report sums recorded fees, which counts every unknown fee as nothing. Here
the unknown ones are filled in, many times, from comparable moves whose fee is known, and the money measures are repeated.

Donors are drawn from the main dataset's moves of the same season, among the N_NEAR with the closest market value (among
moves without a value if the value is missing); the donor's ratio of fee to value is applied to the receiver's value.

    same odds   the donor is any move with a known fee, 0 included: undisclosed moves are paid as often as disclosed ones
    all paid    the donor is a paid move: every undisclosed move was a sale (an extreme case)
    all paid, median   as all paid, but at the season's median ratio of fee to value (or median fee, without a value)
                instead of a donor's: the ratios are skewed, so drawn ones add more money in total than typical ones

An added player's unknown move may be free or undisclosed. It is taken as undisclosed as often as the comparable unpaid
moves of the main dataset are, and otherwise as free.

    python src/missing_fees.py   -> tables/missing_fees.csv         every money measure and date, per scenario
                                    tables/missing_fees_saudi.csv   the Saudi sink index and spending rank
                                    tables/missing_fees_shares.csv  share of moves with a fee, recorded as free, unknown
"""
from __future__ import annotations

import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from clean import load_raw  # noqa: E402
from metrics import gini  # noqa: E402
from networks import ROOT, SEASONS, balanced_panel, load_clean  # noqa: E402
from panel import MONEY, step_pct, step_rank  # noqa: E402

N_DRAWS, N_NEAR = 100, 20
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]


def pick(rng: np.random.Generator, donors: pd.DataFrame, value: np.ndarray) -> np.ndarray:
    """Position of a random donor among the N_NEAR with the closest market value, for every receiver.
    `donors` is sorted by value."""
    n = len(donors)
    near = min(N_NEAR, n)
    start = np.clip(np.searchsorted(donors.mv.to_numpy(), value) - near // 2, 0, n - near)
    return start + rng.integers(0, near, len(value))


def fill(d: pd.DataFrame, rng: np.random.Generator, all_paid: bool, median: bool = False) -> pd.Series:
    """Fees with every undisclosed one filled in. `d` has the columns season, mv, fee and main."""
    fee = d.fee.fillna(0.0).copy()
    unknown = d.fee.isna()
    for _, s in d.groupby("season"):
        for valued in (True, False):
            x = s[s.mv.gt(0) == valued].assign(mv=lambda z: z.mv.where(z.mv > 0, 0.0)).sort_values("mv", kind="stable")
            m, blank = x[x.main], x[unknown[x.index]]
            unpaid, known = m[~m.fee.gt(0)], m[m.fee.gt(0) if all_paid else m.fee.notna()]
            hidden = blank.main.to_numpy() | unpaid.fee.isna().to_numpy()[pick(rng, unpaid, blank.mv.to_numpy())]
            r = blank[hidden]
            if median:
                fee[r.index] = (known.fee / known.mv).median() * r.mv if valued else known.fee.median()
                continue
            donor = known.iloc[pick(rng, known, r.mv.to_numpy())]
            fee[r.index] = donor.fee.to_numpy() * (r.mv.to_numpy() / donor.mv.to_numpy() if valued else 1.0)
    return fee


def season_money(x: pd.DataFrame, big5: set) -> dict:
    """The six money measures of `panel.money`, without building the network."""
    x = x[x.fee > 0]
    bought = x.groupby("dst").fee.sum().reindex(pd.unique(np.r_[x.src, x.dst]), fill_value=0)
    total = x.fee.sum()
    v = x[x.mv > 0]
    return {"total_fees_bn": total / 1e9, "log_fees": np.log(total / 1e9), "median_log_premium": np.log(v.fee / v.mv).median(),
            "gini_spending": gini(bought), "top20_buyer_share": bought.nlargest(20).sum() / total,
            "non_big5_buyer_share": x[~x.dst.isin(big5)].fee.sum() / total,
            "big5_seller_share": x[x.src.isin(big5)].fee.sum() / total}


def saudi(x: pd.DataFrame, league: dict) -> dict:
    """Sink index of the Saudi league and its rank by fees paid to other leagues, in one season."""
    x = x[x.fee > 0]
    a, b = x.src.map(league), x.dst.map(league)
    x, a, b = x[a.ne(b) | a.isna()], a[a.ne(b) | a.isna()], b[a.ne(b) | a.isna()]
    paid, got = x.groupby(b).fee.sum(), x.groupby(a).fee.sum()
    i, o = paid.get("SA1", 0), got.get("SA1", 0)
    return {"sink": (i - o) / (i + o), "spending_rank": int(paid.rank(ascending=False, method="min")["SA1"])}


def one(job) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, nets, big5, league, scenario, draw = job
    if scenario != "recorded":
        d = d.assign(fee=fill(d, np.random.default_rng(draw), scenario != "same odds", scenario == "all paid, median"))
    P = {}
    for n, keep in nets.items():
        x = d if keep is None else d[d.src.isin(keep) & d.dst.isin(keep)]
        P[n] = pd.DataFrame({s: season_money(g, big5) for s, g in x.groupby("season")}).T
    rows = []
    for m in MONEY:
        for t in DATES:
            pct, rk = step_pct(P["baseline"], m, t), {f"rank_{n}": step_rank(P[n][m], t)[1] for n in nets}
            rows.append({"scenario": scenario, "draw": draw, "metric": m, "date": t, "pct": pct, **rk,
                         "passes": bool(abs(pct) >= 0.05 and max(rk.values()) <= 2),
                         "before": P["baseline"].loc[t - 2:t - 1, m].mean(), "after": P["baseline"].loc[t:t + 1, m].mean()})
    sa = [{"scenario": scenario, "draw": draw, "season": s, "fees_bn": P["baseline"].total_fees_bn[s],
           **saudi(d[d.season == s], league)} for s in (2023, 2024, 2025)]
    return pd.DataFrame(rows), pd.DataFrame(sa)


def summary(x: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median, 2.5th and 97.5th percentile over the draws."""
    g = x.drop(columns="draw").astype({c: float for c in x.columns if x[c].dtype == bool}).groupby(["scenario", *keys], sort=False)
    out = {c: g[c].median() for c in x.columns if c not in ("scenario", "draw", "passes", *keys)}
    for c in ("pct", "sink", "spending_rank"):
        if c in x:
            out[f"{c}_lo"], out[f"{c}_hi"] = g[c].quantile(0.025), g[c].quantile(0.975)
    if "passes" in x:
        out["passes"] = g.passes.mean()
    return pd.DataFrame(out).reset_index()


if __name__ == "__main__":
    df, clubs = load_clean()
    main_ids = set(load_raw(fill=False)["transfers"].player_id)
    d = df[df.season.isin(SEASONS)].reset_index(drop=True)
    d = d.assign(main=d.player_id.isin(main_ids))[["season", "src", "dst", "fee", "mv", "main"]]
    known = lambda x: {"moves": len(x), "paid": (x.fee > 0).mean(), "free": (x.fee == 0).mean(), "unknown": x.fee.isna().mean()}
    pd.DataFrame([{"players": n, **known(x)} for n, x in (("all", d), ("main dataset", d[d.main]), ("added", d[~d.main]))]
                 ).round(6).to_csv(ROOT / "tables" / "missing_fees_shares.csv", index=False)
    nets = {"baseline": None, "tracked": set(clubs.club_id), "balanced": balanced_panel(df)}
    big5, league = set(clubs[clubs.group == "Big-5"].club_id), clubs.set_index("club_id").league.to_dict()
    jobs = [(d, nets, big5, league, "recorded", 0)]
    jobs += [(d, nets, big5, league, s, i) for s in ("same odds", "all paid", "all paid, median") for i in range(N_DRAWS)]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count() or 1)) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    summary(pd.concat([a for a, _ in res]), ["metric", "date"]).round(6).to_csv(ROOT / "tables" / "missing_fees.csv", index=False)
    summary(pd.concat([b for _, b in res]), ["season"]).round(6).to_csv(ROOT / "tables" / "missing_fees_saudi.csv", index=False)
