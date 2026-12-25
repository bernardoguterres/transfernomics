"""Network metrics used throughout the analysis."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    x = x[x >= 0]
    if x.sum() == 0:
        return float("nan")
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def undirected_simple(G: nx.DiGraph) -> nx.Graph:
    """Undirected projection; weights of u->v and v->u are summed."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        w = d.get("weight", 1.0)
        if H.has_edge(u, v):
            H[u][v]["weight"] += w
        else:
            H.add_edge(u, v, weight=w)
    return H


def giant_component(G) -> nx.Graph:
    U = G.to_undirected(as_view=False) if G.is_directed() else G
    cc = max(nx.connected_components(U), key=len)
    return U.subgraph(cc).copy()


def avg_path_length(G, n_sources: int | None = 300, seed: int = 0) -> float:
    """Average shortest path on the giant component (undirected, unweighted).

    Exact for small graphs; for larger graphs BFS from `n_sources` random sources.
    """
    GC = giant_component(G)
    nodes = list(GC.nodes)
    rng = np.random.default_rng(seed)
    if n_sources is not None and len(nodes) > n_sources:
        nodes = list(rng.choice(nodes, n_sources, replace=False))
    tot, cnt = 0, 0
    for s in nodes:
        d = nx.single_source_shortest_path_length(GC, s)
        tot += sum(d.values())
        cnt += len(d) - 1
    return tot / cnt


def path_length(U: nx.Graph, n_sources: int = 300, seed: int = 0) -> float:
    """`avg_path_length` (same sources, same value) with SciPy's breadth-first search, several times faster: the
    path length is measured on many thousand rewired and planted networks."""
    GC = giant_component(U)
    nodes = list(GC.nodes)
    src = nodes
    if len(nodes) > n_sources:
        src = list(np.random.default_rng(seed).choice(nodes, n_sources, replace=False))
    pos = {n: i for i, n in enumerate(nodes)}
    D = shortest_path(nx.to_scipy_sparse_array(GC, weight=None), unweighted=True, indices=[pos[n] for n in src])
    return float(D.sum() / (len(src) * (len(nodes) - 1)))


def giant_share(U: nx.Graph) -> float:
    """Share of clubs in the largest connected group."""
    return len(max(nx.connected_components(U), key=len)) / U.number_of_nodes()


def basic_properties(G: nx.DiGraph, path_sources: int | None = 300) -> dict:
    U = undirected_simple(G)
    GC = giant_component(U)
    kin = np.array([d for _, d in G.in_degree()])
    kout = np.array([d for _, d in G.out_degree()])
    return {
        "N": G.number_of_nodes(),
        "L": G.number_of_edges(),
        "density": nx.density(G),
        "mean_degree": 2 * U.number_of_edges() / U.number_of_nodes(),
        "max_in": int(kin.max()),
        "max_out": int(kout.max()),
        "giant_frac": GC.number_of_nodes() / G.number_of_nodes(),
        "avg_path": avg_path_length(U, path_sources),
        "clustering": nx.average_clustering(U),
        "transitivity": nx.transitivity(U),
        "assortativity": nx.degree_assortativity_coefficient(U),
        "reciprocity": nx.reciprocity(G),
    }


def rich_club_top(U: nx.Graph, top: int) -> float:
    """Unweighted rich-club density among the `top` highest-degree nodes."""
    deg = sorted(U.degree, key=lambda x: -x[1])[:top]
    S = U.subgraph([n for n, _ in deg])
    return 2 * S.number_of_edges() / (top * (top - 1))


def weighted_rich_club_top(U: nx.Graph, top: int) -> float:
    """Opsahl et al. (2008) weighted rich-club phi_w for the `top` highest-strength nodes:
    weight among the club divided by the sum of the E_club strongest weights in the network."""
    s = dict(U.degree(weight="weight"))
    club = set(sorted(s, key=lambda n: -s[n])[:top])
    S = U.subgraph(club)
    E = S.number_of_edges()
    if E == 0:
        return 0.0
    w_all = np.sort([d["weight"] for _, _, d in U.edges(data=True)])[::-1]
    return S.size(weight="weight") / w_all[:E].sum()


def strength_concentration(G: nx.DiGraph, top: int = 20) -> dict:
    sin = pd.Series(dict(G.in_degree(weight="weight")))
    sout = pd.Series(dict(G.out_degree(weight="weight")))
    tot = sin.sum()
    return {
        "gini_in": gini(sin),
        "gini_out": gini(sout),
        f"top{top}_buyer_share": sin.nlargest(top).sum() / tot if tot else np.nan,
        f"top{top}_seller_share": sout.nlargest(top).sum() / tot if tot else np.nan,
    }


def group_flows(G: nx.DiGraph, members: set) -> dict:
    """In/out flow of a node group (e.g. Saudi clubs) to the rest of the network."""
    w_in = sum(d["weight"] for u, v, d in G.edges(data=True) if v in members and u not in members)
    w_out = sum(d["weight"] for u, v, d in G.edges(data=True) if u in members and v not in members)
    c_in = sum(d["count"] for u, v, d in G.edges(data=True) if v in members and u not in members)
    c_out = sum(d["count"] for u, v, d in G.edges(data=True) if u in members and v not in members)
    si = lambda a, b: (a - b) / (a + b) if (a + b) else np.nan
    return {"in_w": w_in, "out_w": w_out, "in_n": c_in, "out_n": c_out,
            "sink_index_w": si(w_in, w_out), "sink_index_n": si(c_in, c_out)}
