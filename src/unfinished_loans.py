"""Do loans that are still running when the data end change any result?

A loan is recognised by its return (clean.py, rule 4). The main dataset lists the registered return of many running
loans, and clean.py uses it, but not of all of them; the second dataset was compiled in October 2025. So some loans
of 2025/26 are still counted as permanent moves. This script

1. estimates how many: loans of earlier seasons return after the season's 6 July at a stable rate, so the loans of
   2025/26 seen to return by 6 July 2026 tell how many more there should be;
2. repeats the step test and the Saudi results on two versions in which every season is treated alike:
   `kept` (no loan is removed) and `equal` (a loan is removed only if it returned by 6 July after its season);
3. ranks the leagues by betweenness when only leagues are counted, with bootstrap intervals.

Output: tables/unfinished_loans.csv, tables/unfinished_loans_steps.csv, tables/betweenness_leagues_only.csv
Usage:  python src/unfinished_loans.py      (about 4 minutes on 8 cores)
"""
import networkx as nx
import numpy as np
import pandas as pd

import clean as C
import panel as PN
from networks import ROOT, SEASONS

TAB = ROOT / "tables"
RECENT = [2021, 2022, 2023, 2024]          # seasons that give the usual share of late returns
NETWORKS = ["baseline", "tracked", "balanced"]
B = 300


def with_returns(raw: dict) -> pd.DataFrame:
    """Every move, loans included, with the date of the player's next move, registered future moves included."""
    snapshot, C.SNAPSHOT = C.SNAPSHOT, pd.Timestamp("2100-01-01")
    try:
        df, _ = C.clean(C.CleanConfig(drop_loans=False), raw)
    finally:
        C.SNAPSHOT = snapshot
    df = df.sort_values(["player_id", "date"], kind="stable").reset_index(drop=True)
    df["next_date"] = df.groupby("player_id").date.shift(-1)
    df["late"] = df.next_date > pd.to_datetime((df.season + 1).astype(str) + "-07-06")
    return df[(df.date <= C.SNAPSHOT) & df.season.isin(SEASONS)]


def missed(df: pd.DataFrame, main: set) -> pd.DataFrame:
    """Loans seen per season, and the estimated number still hidden in 2025/26, for each data source."""
    out = df[df.loan_leg.eq("out")].assign(source=np.where(df[df.loan_leg.eq("out")].player_id.isin(main), "main", "second"))
    g = out.groupby(["source", "season"]).agg(loans=("late", "size"), late=("late", "sum"), with_fee=("paid", "sum")).reset_index()
    g["hidden"] = 0.0
    for s, x in g.groupby("source"):
        r = x[x.season.isin(RECENT)]
        share = r.late.sum() / r.loans.sum()
        last = x[x.season == 2025].iloc[0]
        g.loc[last.name, "hidden"] = max((last.loans - last.late) * share / (1 - share) - last.late, 0)
    kept = df[~df.is_loan]
    return g.merge(kept.groupby("season").agg(moves_kept=("paid", "size"), paid_kept=("paid", "sum")).reset_index(), on="season")


def leagues(df: pd.DataFrame, season: int, league: dict) -> pd.DataFrame:
    x = df[df.paid & (df.season == season)]
    e = pd.DataFrame({"a": x.src.map(league).fillna(x.src.astype(str)), "b": x.dst.map(league).fillna(x.dst.astype(str)), "fee": x.fee})
    return e[e.a != e.b]


def ranks(e: pd.DataFrame, codes: set) -> tuple[float, float]:
    """The Saudi league's betweenness rank with untracked clubs as nodes, and with leagues only."""
    U = nx.Graph(list(zip(e.a, e.b)))
    L = sorted(codes & set(U))
    r = [pd.Series(nx.betweenness_centrality(G))[L].rank(ascending=False).get("SA1", np.nan) for G in (U, U.subgraph(L))]
    return r[0], r[1]


if __name__ == "__main__":
    raw, clubs = C.load_raw(), C.club_table()
    main = set(C.load_raw(fill=False)["transfers"].player_id)
    league = clubs.set_index("club_id").league.to_dict()
    codes, saudi = set(clubs.league), set(clubs[clubs.group == "Saudi"].club_id)
    full = with_returns(raw)
    missed(full, main).to_csv(TAB / "unfinished_loans.csv", index=False)

    base = full[~full.is_loan]
    versions = {"baseline": base, "kept": C.clean(C.CleanConfig(detect_loans=False), raw)[0],
                "equal": full[~full.is_loan | (full.loan_leg.eq("out") & full.late)]}
    rows = []
    for name, d in versions.items():
        for s in (2023, 2024, 2025):
            x = d[d.paid & (d.season == s)]
            paid = x[x.dst.isin(saudi) & ~x.src.isin(saudi)].fee.sum()
            got = x[x.src.isin(saudi) & ~x.dst.isin(saudi)].fee.sum()
            e = leagues(d, s, league)
            r = ranks(e, codes)
            row = {"version": name, "season": s, "sink_index": (paid - got) / (paid + got), "betweenness_rank": r[0], "leagues_only_rank": r[1]}
            if name == "baseline":
                b = [ranks(e.sample(len(e), replace=True, random_state=i), codes)[1] for i in range(B)]
                row |= {"leagues_only_lo": np.nanpercentile(b, 2.5), "leagues_only_hi": np.nanpercentile(b, 97.5)}
            rows.append(row)
    pd.DataFrame(rows).to_csv(TAB / "betweenness_leagues_only.csv", index=False)

    steps = []
    for name, layer, n_null in (("kept", "paid", 60), ("equal", "paid", 60), ("equal", "movement", 12)):
        p = PN.add_units(PN.compute(versions[name], clubs, NETWORKS, n_null=n_null, layer=layer))
        p = {k: g.drop(columns="network").set_index("season") for k, g in p.groupby("network")}
        for t in (2017, 2023):
            for m in (PN.MONEY if layer == "paid" else []) + PN.TOPO:
                r = [PN.step_rank(p[k][m], t)[1] for k in NETWORKS]
                pct = PN.step_pct(p["baseline"], m, t)
                steps.append({"version": name, "layer": layer, "date": t, "metric": m, "pct": pct,
                              **{f"rank_{k}": v for k, v in zip(NETWORKS, r)}, "robust": max(r) <= 2 and abs(pct) >= 0.05})
    pd.DataFrame(steps).to_csv(TAB / "unfinished_loans_steps.csv", index=False)
    print(pd.DataFrame(steps).query("robust").to_string())
