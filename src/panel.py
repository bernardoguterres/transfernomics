"""One season x metric panel for every analysis (notebooks 04, 05, 11 and 14).

For each season of the paid layer the panel holds six money metrics and seven topology metrics. The step
test ranks nine dates by the size of a change, so every metric must be in a unit that does not grow with the
market, whose recorded size triples over the twelve seasons:

* total fees enter in logs (`log_fees`), so equal percentage changes count equally at every date;
* the seven topology metrics enter as their excess over degree-preserving rewirings of that season's network,
  `{metric}_x` = raw value - null mean. Their z-scores (`{metric}_z`) divide this by the null's standard
  deviation, which shrinks as the network grows, so the same rewiring gives a larger z in a later season.
  z says whether a season differs from chance; the excess says by how much. The excess removes what the clubs'
  degrees explain, not every effect of having more links: `equal_links.py` repeats the test at equal size.

Transitivity (closed triangles over the whole network) is stored in the same way, as a second measure of
clustering, but it is not one of the thirteen metrics.

With few rewirings the noise in the null decides close ranks, so we use N_NULL = 1000 and compute every
panel once, here:

    python src/panel.py            -> tables/metric_panels.csv           (about 15 minutes on 8 cores)
                                      tables/metric_panels_movement.csv  (all permanent moves, topology only)
    python src/panel.py movement   -> the second file only

Networks: all clubs, tracked clubs only, the balanced panel, the balanced panel plus every Saudi club, and all
clubs without the Saudi league.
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
from metrics import giant_share, path_length, rich_club_top, strength_concentration, undirected_simple  # noqa: E402
from networks import ROOT, SEASONS, balanced_panel, build_graph, load_clean  # noqa: E402
from nulls import rewire_directed, rewire_undirected, zscore  # noqa: E402

N_NULL, N_NULL_MOVEMENT = 1000, 200
FILE = ROOT / "tables" / "metric_panels.csv"
FILE_MOVEMENT = ROOT / "tables" / "metric_panels_movement.csv"
MONEY = ["log_fees", "median_log_premium", "gini_spending", "top20_buyer_share", "non_big5_buyer_share",
         "big5_seller_share"]
NULLED = ["reciprocity", "clustering", "assortativity", "rich_club20", "modularity", "avg_path", "giant_frac"]
STORED = [*NULLED, "transitivity"]                                    # compared with the null, in this order
TOPO = [f"{k}_x" for k in NULLED]
LOG_RATIO = {"median_log_premium"}      # logs of a ratio: a change is read as exp(step) - 1, as the log can be zero
LEVEL = {"log_fees": "total_fees_bn", **{f"{k}_x": f"{k}_raw" for k in STORED}}   # the raw level behind a metric


def modularity(U: nx.Graph, seed: int = 1) -> float:
    return nx.community.modularity(U, nx.community.louvain_communities(U, seed=seed))


def topology(g: nx.DiGraph, U: nx.Graph) -> dict:
    """Raw values of the metrics that are compared with rewired networks."""
    return {"reciprocity": nx.reciprocity(g), "clustering": nx.average_clustering(U),
            "assortativity": nx.degree_assortativity_coefficient(U), "rich_club20": rich_club_top(U, 20),
            "modularity": modularity(U), "avg_path": path_length(undirected_simple(g)), "giant_frac": giant_share(U),
            "transitivity": nx.transitivity(U)}


def null_values(g: nx.DiGraph, U: nx.Graph, seed: int) -> list[float]:
    """The same metrics on one rewiring. The rich club and modularity use an undirected rewiring (degrees kept),
    the others a directed one (in- and out-degrees kept)."""
    h = rewire_directed(g, seed=seed)
    hu = nx.Graph(undirected_simple(h).edges())
    hu2 = rewire_undirected(U, seed=seed)
    return [nx.reciprocity(h), nx.average_clustering(hu), nx.degree_assortativity_coefficient(hu),
            rich_club_top(hu2, 20), modularity(hu2, seed=seed), path_length(hu), giant_share(hu), nx.transitivity(hu)]


def money(x: pd.DataFrame, g: nx.DiGraph, big5: set) -> dict:
    conc, total = strength_concentration(g, 20), x.fee.sum()
    return {"total_fees_bn": total / 1e9, "median_log_premium": np.log(x.fee / x.mv)[x.mv > 0].median(),
            "gini_spending": conc["gini_in"], "top20_buyer_share": conc["top20_buyer_share"],
            "non_big5_buyer_share": x[~x.dst.isin(big5)].fee.sum() / total,
            "big5_seller_share": x[x.src.isin(big5)].fee.sum() / total}


def keep_sets(df: pd.DataFrame, clubs: pd.DataFrame) -> dict[str, set | None]:
    everyone = set(df.src) | set(df.dst)
    return {"baseline": None, "tracked": set(clubs.club_id), "balanced": balanced_panel(df),
            "balanced_saudi": balanced_panel(df) | set(clubs[clubs.group == "Saudi"].club_id),
            "no_saudi": everyone - set(clubs[clubs.group == "Saudi"].club_id)}


def season_row(args) -> dict:
    """Panel row for one network and season."""
    x, network, season, big5, n_null, layer = args
    g = build_graph(x, [season], layer)
    U = undirected_simple(g)
    Uu = nx.Graph(U.edges())
    raw = topology(g, Uu)
    nul = np.array([null_values(g, Uu, i) for i in range(n_null)])
    return {"network": network, "season": season, **(money(x, g, big5) if layer == "paid" else {}),
            **{f"{k}_z": zscore(raw[k], nul[:, j]) for j, k in enumerate(STORED)},
            **{f"{k}_raw": v for k, v in raw.items()},
            **{f"{k}_null_mean": m for k, m in zip(STORED, nul.mean(axis=0))},
            **{f"{k}_null_sd": m for k, m in zip(STORED, nul.std(axis=0, ddof=1))},
            "recip_pairs": sum(1 for u, v in g.edges if g.has_edge(v, u)) // 2, "clubs": g.number_of_nodes(),
            "links": g.number_of_edges()}


def compute(df, clubs, networks=None, n_null: int = N_NULL, workers: int = 8, layer: str = "paid") -> pd.DataFrame:
    """One row per network and season. On the movement layer only the topology is measured."""
    big5 = set(clubs[clubs.group == "Big-5"].club_id)
    jobs = []
    for name, keep in keep_sets(df, clubs).items():
        if networks is not None and name not in networks:
            continue
        d = df[df.paid] if layer == "paid" else df
        d = d if keep is None else d[d.src.isin(keep) & d.dst.isin(keep)]
        jobs += [(d[d.season == s], name, s, big5, n_null, layer) for s in SEASONS]
    jobs.sort(key=lambda j: -len(j[0]))                       # longest first, so the workers finish together
    with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as ex:
        out = pd.DataFrame(list(ex.map(season_row, jobs)))
    return out.sort_values(["network", "season"]).reset_index(drop=True)


def add_units(p: pd.DataFrame) -> pd.DataFrame:
    """Add the units of the step test: the excess over the null and, on the paid layer, log fees."""
    p = p.assign(**{f"{k}_x": p[f"{k}_raw"] - p[f"{k}_null_mean"] for k in STORED})
    return p.assign(log_fees=np.log(p.total_fees_bn)) if "total_fees_bn" in p else p


def load_panels(file=None) -> dict[str, pd.DataFrame]:
    """{network: season x metric DataFrame} from tables/metric_panels.csv (or the movement-layer file), with the
    metrics of the step test added."""
    p = add_units(pd.read_csv(file or FILE))
    return {k: g.drop(columns="network").set_index("season") for k, g in p.groupby("network")}


def step_change(y: pd.Series, t: int, k: int = 2) -> float:
    """Mean of the k seasons from t minus mean of the k seasons before t."""
    return y.loc[t:t + k - 1].mean() - y.loc[t - k:t - 1].mean()


def step_pct(p: pd.DataFrame, m: str, t: int, k: int = 2) -> float:
    """Size of the step as a share of the level before the date. For a metric measured as an excess over the null it
    is the step in the excess over the raw level; for fees it is the change in euros, not in logs. The premium is the log
    of fee / value: its zero means "fee equals value", not "nothing", so a share of its level has no meaning (and divides
    by zero when the median fee equals the value). exp(step) - 1 is the relative change in fee / value itself."""
    if m in LOG_RATIO:
        return float(np.expm1(step_change(p[m], t, k)))
    level = p[LEVEL.get(m, m)]
    y = p[m] if m.endswith("_x") else level
    return step_change(y, t, k) / abs(level.loc[t - k:t - 1].mean())


def step_rank(y: pd.Series, t: int, k: int = 2) -> tuple[float, int]:
    """The step at t and its rank by size among all dates with k seasons on each side (1 = largest)."""
    dates = [c for c in y.index if c - k in y.index and c + k - 1 in y.index]
    d = pd.Series({c: step_change(y, c, k) for c in dates})
    return d[t], int((d.abs() >= abs(d[t])).sum())


if __name__ == "__main__":
    data = load_clean()
    if "movement" not in sys.argv[1:]:
        compute(*data).to_csv(FILE, index=False)
    # All permanent moves, free ones included: four times as many links, so fewer randomisations.
    compute(*data, n_null=N_NULL_MOVEMENT, layer="movement").to_csv(FILE_MOVEMENT, index=False)
