"""Do the structural changes depend on the network having more links in later seasons?

If earlier seasons recorded a smaller part of the market, they also hide triangles and two-way links. Here every season is cut to the same number of links: the smallest season's, drawn at random without
replacement. The excess of the seven topology metrics and of transitivity is measured on every draw against fresh
rewirings of that draw and averaged, and the step test of the report is repeated on the averages.

The check is strict. Keeping a random share p of the links keeps a triangle's third side, or a link's reverse, with
probability of about p, so clustering, transitivity and reciprocity fall in proportion to p. If the market truly grew,
this hides a rise; only if the extra links are better recording is the comparison fair.

    python src/equal_links.py   -> tables/equal_links.csv        one row per metric and date
                                   tables/equal_links_seasons.csv the averages behind it
"""
from __future__ import annotations

import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metrics import undirected_simple  # noqa: E402
from networks import ROOT, SEASONS, load_clean  # noqa: E402
from panel import LEVEL, STORED, keep_sets, null_values, step_change, step_rank, topology  # noqa: E402

N_DRAWS, N_NULL = 100, 5
NETS = ("baseline", "tracked", "balanced")


def thin(edges: list, n: int, rng: np.random.Generator) -> nx.DiGraph:
    """The network on n of the links, drawn at random without replacement."""
    keep = np.sort(rng.choice(len(edges), n, replace=False))
    return nx.DiGraph([edges[i] for i in keep])


def one_draw(args) -> dict:
    edges, n, network, season, draw = args
    seed = 100_000 * NETS.index(network) + 1000 * (season - 2000) + draw
    g = thin(edges, n, np.random.default_rng(seed))
    U = nx.Graph(undirected_simple(g).edges())
    raw = topology(g, U)
    null = np.mean([null_values(g, U, N_NULL * seed + i) for i in range(N_NULL)], axis=0)
    return {"network": network, "season": season, "links": n, **{f"{k}_raw": raw[k] for k in STORED},
            **{f"{k}_x": raw[k] - m for k, m in zip(STORED, null)}}


def steps(p: pd.DataFrame) -> pd.DataFrame:
    """Step, size and rank of every metric at every date, and whether the change passes the report's rule."""
    P = {n: g.set_index("season") for n, g in p.groupby("network")}
    out = []
    for m in (f"{k}_x" for k in STORED):
        for t in range(2016, 2025):
            s = {n: step_rank(P[n][m], t) for n in NETS}
            level = P["baseline"][LEVEL[m]].loc[t - 2:t - 1].mean()
            pct = step_change(P["baseline"][m], t) / abs(level)
            out.append({"metric": m, "date": t, "pct": pct, **{f"step_{n}": v[0] for n, v in s.items()},
                        **{f"rank_{n}": v[1] for n, v in s.items()},
                        "passes": bool(abs(pct) >= .05 and max(v[1] for v in s.values()) <= 2)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df, clubs = load_clean()
    jobs = []
    for name, keep in keep_sets(df, clubs).items():
        if name not in NETS:
            continue
        d = df[df.paid & df.season.isin(SEASONS)]
        d = d if keep is None else d[d.src.isin(keep) & d.dst.isin(keep)]
        links = {s: sorted({(u, v) for u, v in zip(x.src, x.dst) if u != v}) for s, x in d.groupby("season")}
        n = min(map(len, links.values()))
        jobs += [(links[s], n, name, s, i) for s in SEASONS for i in range(N_DRAWS)]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count() or 1)) as ex:
        rows = pd.DataFrame(list(ex.map(one_draw, jobs, chunksize=8)))
    mean = rows.groupby(["network", "season"]).mean().reset_index()
    mean.round(6).to_csv(ROOT / "tables" / "equal_links_seasons.csv", index=False)
    steps(mean).round(6).to_csv(ROOT / "tables" / "equal_links.csv", index=False)
