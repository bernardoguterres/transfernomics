"""Structural constraints of the season networks in Table 1 (report/tab_basic.tex).

For the undirected, unweighted giant component of each season network (paid and movement layers,
seasons 14/15, 16/17, 17/18, 22/23, 23/24, 25/26):

  tables/assort_range.csv  degree assortativity r against the range [r_min, r_max] reachable by
                           degree-preserving rewiring that keeps the graph simple and connected
                           (Zhou & Mondragon 2007), and r_rand, the mean r of 20 connected
                           degree-preserving randomisations; position = (r - r_min) / (r_max - r_min).
  tables/assort_bounds_check.csv  the two bounds searched again from STARTS starting networks: lowest and
                           highest value found, and how far the position of r moves if the best are used.
  tables/small_world.csv   average shortest path and average clustering against Erdos-Renyi
                           G(N, L) graphs with the same N and L (mean of 10 draws, giant component),
                           and the estimate ln N / ln <k>.

Note that r here is computed on the giant component, so it differs from Table 1, which reports r
for the whole network (including the small components). The path length matches Table 1 (it is
computed on the giant component there too, by BFS from the same 300 random sources).

Usage:  python src/structural_constraints.py      (run by run_notebooks.sh; ~6 min)
"""
from __future__ import annotations

import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from constraints import assortativity_range, bound, er_comparison  # noqa: E402
from metrics import giant_component, undirected_simple  # noqa: E402
from networks import load_clean, season_graphs  # noqa: E402

TAB = pathlib.Path(__file__).resolve().parents[1] / "tables"
SEASONS = [2014, 2016, 2017, 2022, 2023, 2025]     # the seasons shown in Table 1
PATIENCE, CAP = 100, 5000   # stop after PATIENCE*L consecutive failed attempts; hard cap CAP*L attempts
N_RANDOM, N_ER = 20, 10
STARTS = {"movement": 3, "paid": 10}


def bounds_check(df, clubs, ar):
    """How much do r_min and r_max depend on where the search starts?"""
    jobs = []
    for layer in ["movement", "paid"]:
        for s, g in season_graphs(df, layer, clubs, seasons=SEASONS).items():
            GC = nx.Graph(giant_component(undirected_simple(g)).edges())
            GC.remove_edges_from(list(nx.selfloop_edges(GC)))
            jobs += [((layer, s), GC, d, k, PATIENCE) for d in ("min", "max") for k in range(STARTS[layer])]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count() or 1)) as ex:
        r = pd.DataFrame([(*k, d, i, x) for k, d, i, x in ex.map(bound, jobs)], columns=["layer", "season", "side", "start", "r"])
    g = r.groupby(["layer", "season", "side"]).r.agg(["min", "max"]).unstack()
    o = ar.set_index(["layer", "season"])
    out = pd.DataFrame({"starts": r.groupby(["layer", "season"]).start.nunique(),
                        "r_min_lowest": g["min"]["min"], "r_min_highest": g["max"]["min"],
                        "r_max_lowest": g["min"]["max"], "r_max_highest": g["max"]["max"]})
    lo, hi = out.r_min_lowest.clip(upper=o.r_min), out.r_max_highest.clip(lower=o.r_max)
    out["position_best"], out["position"] = (o.r - lo) / (hi - lo), o.position
    out["position_rand_best"], out["position_rand"] = (o.r_rand - lo) / (hi - lo), o.position_rand
    out.reset_index().round(6).to_csv(TAB / "assort_bounds_check.csv", index=False)


def main():
    df, clubs = load_clean()
    ar, sw = [], []
    for layer in ["paid", "movement"]:
        for s, g in season_graphs(df, layer, clubs, seasons=SEASONS).items():
            t0 = time.time()
            GC = giant_component(undirected_simple(g))
            GC.remove_edges_from(list(nx.selfloop_edges(GC)))
            a = assortativity_range(GC, n_random=N_RANDOM, seed=0, patience_per_edge=PATIENCE,
                                    max_attempts_per_edge=CAP)
            ar.append({"layer": layer, "season": s, **a})
            sw.append({"layer": layer, "season": s, **er_comparison(GC, n_draws=N_ER, seed=0)})
            print(f"{layer:8s} {s}: r={a['r']:.3f} in [{a['r_min']:.3f}, {a['r_max']:.3f}], "
                  f"r_rand={a['r_rand']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    ar = pd.DataFrame(ar)
    assert ar.converged_max.all() and ar.converged_min.all(), "rewiring hit the attempt cap"
    ar.to_csv(TAB / "assort_range.csv", index=False)
    bounds_check(df, clubs, ar)
    sw = pd.DataFrame(sw)
    sw["path_ratio"] = sw.avg_path / sw.avg_path_er
    sw["clustering_ratio"] = sw.clustering / sw.clustering_er
    sw.to_csv(TAB / "small_world.csv", index=False)


if __name__ == "__main__":
    main()
