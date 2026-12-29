"""Does the choice of null model matter, and which clubs drive the two measures of clustering?

`panel.py` compares clustering, transitivity, assortativity, path length and the giant component with a *directed*
rewiring. It keeps every club's numbers of sellers and buyers, but not exactly its number of partners: a two-way pair is
two links and one partner, and rewiring breaks most pairs up, so the undirected projection of the null has more links than
the real one. Here the same five measures are compared with an *undirected* rewiring of the projection, which keeps every
club's number of partners exactly, and the step test of the report is repeated.

Because this null keeps degrees, each club stays in its degree class, and the excess of both measures of clustering
splits exactly into the classes' contributions:

    mean local clustering  (1/N) sum_i c_i                 every club counts once (0 with fewer than two partners)
    transitivity           sum_i t_i / sum_i k_i(k_i-1)/2  every connected triple counts once, so hubs dominate
                           (t_i: linked pairs among the partners of club i, c_i = t_i / (k_i(k_i-1)/2))

    python src/undirected_null.py   -> tables/undirected_null.csv          season values, both layers
                                       tables/undirected_null_steps.csv    steps, ranks and the rule under both nulls
                                       tables/clustering_by_degree.csv     steps split by degree class (paid layer)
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
from metrics import giant_share, path_length, undirected_simple  # noqa: E402
from networks import ROOT, SEASONS, build_graph, load_clean  # noqa: E402
from nulls import rewire_directed, rewire_undirected  # noqa: E402
from panel import FILE, FILE_MOVEMENT, keep_sets, load_panels, step_change, step_rank  # noqa: E402

NETS = ("baseline", "tracked", "balanced")
N_NULL = {"paid": 1000, "movement": 200}
METRICS = ["clustering", "transitivity", "assortativity", "avg_path", "giant_frac"]
CLASSES = {"low": (2, 4), "medium": (5, 9), "high": (10, 10 ** 9)}          # numbers of partners
PARTS = [f"{w}_{c}" for w in ("local", "triples") for c in CLASSES]
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]


def by_class(U: nx.Graph) -> list[float]:
    """Each degree class's contribution to mean local clustering, then to transitivity."""
    k = np.array([d for _, d in U.degree()], float)
    t = np.array(list(nx.triangles(U).values()), float)
    w = k * (k - 1) / 2
    c = np.divide(t, w, out=np.zeros_like(t), where=w > 0)
    masks = [(k >= a) & (k <= b) for a, b in CLASSES.values()]
    return [c[m].sum() / len(k) for m in masks] + [t[m].sum() / w.sum() for m in masks]


def values(U: nx.Graph) -> list[float]:
    parts = by_class(U)
    return [sum(parts[:3]), sum(parts[3:]), nx.degree_assortativity_coefficient(U), path_length(U), giant_share(U), *parts]


def season_row(job) -> dict:
    x, network, season, layer, first, n = job
    g = build_graph(x, [season], layer)
    U = nx.Graph(undirected_simple(g).edges())
    nul = np.array([values(rewire_undirected(U, seed=i)) for i in range(first, first + n)])
    links_dir = [undirected_simple(rewire_directed(g, seed=i)).number_of_edges() for i in range(first, first + min(n, 5))]
    return {"layer": layer, "network": network, "season": season, "n": n, "partner_links": U.number_of_edges(),
            "links_directed_null": float(np.mean(links_dir)), "raw": values(U), "sum": nul.sum(0), "sq": (nul ** 2).sum(0)}


def panel(rows: list[dict]) -> pd.DataFrame:
    """Pool the blocks of randomisations of one season."""
    out = []
    for key, g in pd.DataFrame(rows).groupby(["layer", "network", "season"], sort=False):
        n, raw = g.n.sum(), g.raw.iloc[0]
        mean = np.sum(list(g["sum"]), axis=0) / n
        sd = np.sqrt(np.maximum(np.sum(list(g.sq), axis=0) / n - mean ** 2, 0) * n / (n - 1))
        r = dict(zip(["layer", "network", "season"], key), partner_links=g.partner_links.iloc[0],
                 links_directed_null=g.links_directed_null.mean())
        for m, a, b, c in zip(METRICS + PARTS, raw, mean, sd):
            r.update({f"{m}_raw": a, f"{m}_null_mean": b, f"{m}_null_sd": c})
        out.append(r)
    return pd.DataFrame(out).sort_values(["layer", "network", "season"]).reset_index(drop=True)


def steps(p: pd.DataFrame) -> pd.DataFrame:
    """The step test under both nulls: size, ranks and whether the change passes the report's rule."""
    out = []
    for layer, file in (("paid", FILE), ("movement", FILE_MOVEMENT)):
        D = load_panels(file)
        U = {n: g.set_index("season") for n, g in p[p.layer == layer].groupby("network")}
        for m in METRICS:
            for null, P in (("directed", D), ("undirected", U)):
                x = {n: P[n][f"{m}_raw"] - P[n][f"{m}_null_mean"] for n in NETS}
                for t in DATES:
                    pct = step_change(x["baseline"], t) / abs(P["baseline"].loc[t - 2:t - 1, f"{m}_raw"].mean())
                    rk = {f"rank_{n}": step_rank(x[n], t)[1] for n in NETS}
                    out.append({"layer": layer, "metric": m, "null": null, "date": t, "pct": pct, **rk,
                                "passes": bool(abs(pct) >= 0.05 and max(rk.values()) <= 2)})
    return pd.DataFrame(out)


def classes(p: pd.DataFrame) -> pd.DataFrame:
    """Contribution of each degree class to the step in the excess, as a share of the measure's level before."""
    P, out = p[(p.layer == "paid") & (p.network == "baseline")].set_index("season"), []
    for t in DATES:
        for w, m in (("local", "clustering"), ("triples", "transitivity")):
            level = P.loc[t - 2:t - 1, f"{m}_raw"].mean()
            r = {c: step_change(P[f"{w}_{c}_raw"] - P[f"{w}_{c}_null_mean"], t) / level for c in CLASSES}
            out.append({"date": t, "metric": m, **r, "total": sum(r.values())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df, clubs = load_clean()
    jobs = []
    for layer in ("movement", "paid"):
        block = 50 if layer == "movement" else 125
        for name, keep in keep_sets(df, clubs).items():
            if name not in NETS:
                continue
            d = df[df.paid] if layer == "paid" else df
            d = d if keep is None else d[d.src.isin(keep) & d.dst.isin(keep)]
            jobs += [(d[d.season == s], name, s, layer, i, block) for s in SEASONS for i in range(0, N_NULL[layer], block)]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count() or 1)) as ex:
        p = panel(list(ex.map(season_row, jobs)))
    p.round(8).to_csv(ROOT / "tables" / "undirected_null.csv", index=False)
    steps(p).round(6).to_csv(ROOT / "tables" / "undirected_null_steps.csv", index=False)
    classes(p).round(6).to_csv(ROOT / "tables" / "clustering_by_degree.csv", index=False)
