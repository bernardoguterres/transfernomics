"""Which clubs produce the rise in assortativity at 2022/23, the robust structural change between the events?

Leave one league out: drop all its clubs, recompute the excess of degree assortativity over degree-preserving
rewirings, and compare the step (2022/23-2023/24 against 2020/21-2021/22) with the step on all clubs. The Big-5
leagues are also dropped together. Writes tables/break_by_league.csv. Takes under a minute.
"""
from __future__ import annotations

import os
import pathlib
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd

from metrics import undirected_simple
from networks import build_graph, load_clean
from nulls import rewire_directed

TAB = pathlib.Path(__file__).resolve().parent.parent / "tables"
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]
SEASONS = [2020, 2021, 2022, 2023]
N_NULL = 50


def assortativity(g: nx.DiGraph) -> float:
    return nx.degree_assortativity_coefficient(nx.Graph(undirected_simple(g).edges()))


def excess(args) -> dict:
    x, dropped, season = args
    g = build_graph(x, [season], "paid")
    null = np.mean([assortativity(rewire_directed(g, seed=i)) for i in range(N_NULL)])
    return {"dropped": dropped, "season": season, "excess": assortativity(g) - null}


def main() -> pd.DataFrame:
    df, clubs = load_clean()
    groups = {"none": [], "Big-5": BIG5, **{lg: [lg] for lg in sorted(clubs.league.unique())}}
    df = df[df.season.isin(SEASONS)]
    jobs = []
    for name, leagues in groups.items():
        out = set(clubs[clubs.league.isin(leagues)].club_id)
        x = df[~df.src.isin(out) & ~df.dst.isin(out)]
        jobs += [(x, name, s) for s in SEASONS]
    with ProcessPoolExecutor(int(os.environ.get("N_JOBS", 6))) as pool:
        d = pd.DataFrame(pool.map(excess, jobs)).pivot(index="dropped", columns="season", values="excess")
    d["step"] = d[[2022, 2023]].mean(axis=1) - d[[2020, 2021]].mean(axis=1)
    d["share_kept"] = d.step / d.step["none"]
    d.columns = d.columns.astype(str)
    return d.sort_values("step")


if __name__ == "__main__":
    out = main()
    out.to_csv(TAB / "break_by_league.csv")
    print(out.round(3).to_string())
