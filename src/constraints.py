"""Structural constraints of a degree sequence (Zhou & Mondragon 2007) and small-world baselines.

For a fixed degree sequence, the degree assortativity r (Newman 2002) of a graph depends only on
S = sum over links of k_u * k_v: every other term of r is a function of the degree sequence alone.
So a degree-preserving rewiring that raises S raises r, and r can be tracked incrementally.

`extreme_rewire` follows Zhou & Mondragon (2007, New J. Phys. 9:173, "Structural constraints in
complex networks"): pick two links at random, order their four end nodes by degree and propose
the rewiring that joins the two highest-degree nodes and the two lowest (assortative direction)
or the highest with the lowest and the middle two (disassortative direction). The proposal is
accepted only if it strictly increases (resp. decreases) S and keeps the graph simple and
connected. The search stops after `patience_per_edge * L` consecutive failed attempts (no
improvement found), or at the hard cap `max_attempts_per_edge * L` attempts. It accepts improvements only,
so it ends at a network that no single swap it tries can improve: r_min and r_max are approximate bounds,
not proven extremes. `bound` repeats the search from randomised starting networks (structural_constraints.py).

`connected_random_rewire` is the Maslov & Sneppen (2002) swap of nulls.py restricted to swaps
that keep the graph connected, so that r_rand is comparable with r_min and r_max.

All graphs are undirected, unweighted and simple; nodes must be sortable (club ids are ints).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from metrics import avg_path_length, giant_component


# --------------------------------------------------------------------------- helpers
def _prepare(G: nx.Graph):
    """Sorted edge list (u < v), adjacency sets and degrees of a simple connected graph."""
    if G.is_directed():
        raise ValueError("expected an undirected graph")
    if not nx.is_connected(G):
        raise ValueError("expected a connected graph (pass the giant component)")
    edges = sorted({(min(u, v), max(u, v)) for u, v in G.edges() if u != v})
    adj = {n: set() for n in sorted(G.nodes)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    deg = {n: len(a) for n, a in adj.items()}
    return edges, adj, deg


def _assort_consts(deg: dict, L: int) -> tuple[float, float]:
    """mean and variance terms of Newman's r, fixed by the degree sequence."""
    k = np.fromiter(deg.values(), dtype=float)
    mu = (k ** 2).sum() / (2 * L)          # L^-1 sum_links (j + k) / 2
    var = (k ** 3).sum() / (2 * L) - mu ** 2  # L^-1 sum_links (j^2 + k^2) / 2 - mu^2
    return mu, var


def assortativity_from_sum(S: float, deg: dict, L: int) -> float:
    """Newman's degree assortativity r from S = sum over links of k_u * k_v."""
    mu, var = _assort_consts(deg, L)
    return float((S / L - mu ** 2) / var)


def degree_product_sum(edges, deg) -> float:
    return float(sum(deg[u] * deg[v] for u, v in edges))


def _connected(adj: dict, s, t) -> bool:
    """Bidirectional BFS: is t reachable from s? Expands the smaller frontier, so a swap that
    cuts off a small piece is detected after exploring only that piece."""
    if s == t:
        return True
    seen_a, seen_b = {s}, {t}
    front_a, front_b = [s], [t]
    while front_a and front_b:
        if len(front_a) > len(front_b):
            front_a, front_b, seen_a, seen_b = front_b, front_a, seen_b, seen_a
        nxt = []
        for u in front_a:
            for w in adj[u]:
                if w in seen_b:
                    return True
                if w not in seen_a:
                    seen_a.add(w)
                    nxt.append(w)
        front_a = nxt
    return False


def _try_swap(adj, a, b, c, d, p, q, s, t) -> bool:
    """Replace links a-b, c-d by p-q, s-t if the result is simple and connected (in place)."""
    if q in adj[p] or t in adj[s]:
        return False  # would create a multi-edge
    adj[a].discard(b); adj[b].discard(a); adj[c].discard(d); adj[d].discard(c)
    adj[p].add(q); adj[q].add(p); adj[s].add(t); adj[t].add(s)
    # The new links each join an end of a-b to an end of c-d, so the graph stays connected
    # iff a can still reach b (then all four ends, and hence every node, are connected).
    if _connected(adj, a, b):
        return True
    adj[p].discard(q); adj[q].discard(p); adj[s].discard(t); adj[t].discard(s)
    adj[a].add(b); adj[b].add(a); adj[c].add(d); adj[d].add(c)
    return False


def _graph(G: nx.Graph, edges) -> nx.Graph:
    H = nx.Graph()
    H.add_nodes_from(sorted(G.nodes))
    H.add_edges_from(edges)
    return H


# --------------------------------------------------------------------------- Zhou-Mondragon
def extreme_rewire(G: nx.Graph, direction: str = "max", seed: int = 0, patience_per_edge: int = 20,
                   max_attempts_per_edge: int = 5000) -> tuple[nx.Graph, dict]:
    """Rewire a connected simple graph towards maximal ("max") or minimal ("min") assortativity
    at fixed degrees, keeping it simple and connected. Returns the rewired graph and a dict with
    r, the number of attempts and accepted swaps, and whether the patience criterion was met
    (`converged`) before the hard cap."""
    if direction not in ("max", "min"):
        raise ValueError(direction)
    sign = 1 if direction == "max" else -1
    edges, adj, deg = _prepare(G)
    L = len(edges)
    S = degree_product_sum(edges, deg)
    patience, cap = patience_per_edge * L, max_attempts_per_edge * L
    rng = np.random.default_rng(seed)
    attempts = accepted = fails = 0
    while fails < patience and attempts < cap:
        picks = rng.integers(0, L, size=(min(65536, cap - attempts), 2))
        for i, j in picks.tolist():
            attempts += 1
            fails += 1
            if i != j:
                a, b = edges[i]
                c, d = edges[j]
                if len({a, b, c, d}) == 4:
                    w, x, y, z = sorted((a, b, c, d), key=lambda n: (deg[n], n))  # w lowest ... z highest
                    (p, q), (s, t) = ((z, y), (x, w)) if sign > 0 else ((z, w), (y, x))
                    dS = deg[p] * deg[q] + deg[s] * deg[t] - deg[a] * deg[b] - deg[c] * deg[d]
                    if sign * dS > 0 and _try_swap(adj, a, b, c, d, p, q, s, t):
                        edges[i], edges[j] = (min(p, q), max(p, q)), (min(s, t), max(s, t))
                        S += dS
                        accepted += 1
                        fails = 0
            if fails >= patience or attempts >= cap:
                break
    info = {"r": assortativity_from_sum(S, deg, L), "attempts": attempts, "accepted": accepted,
            "converged": fails >= patience}
    return _graph(G, edges), info


def connected_random_rewire(G: nx.Graph, seed: int = 0, swaps_per_edge: int = 10) -> nx.Graph:
    """Maslov-Sneppen degree-preserving randomisation that keeps the graph simple and connected:
    `swaps_per_edge * L` successful swaps a-b, c-d -> a-d, c-b."""
    edges, adj, deg = _prepare(G)
    L = len(edges)
    target = swaps_per_edge * L
    rng = np.random.default_rng(seed)
    done = attempts = 0
    while done < target:
        attempts += 1
        if attempts > 1000 * target:
            raise RuntimeError("connected rewiring is stuck")
        i, j = rng.integers(0, L, size=2)
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        if _try_swap(adj, a, b, c, d, a, d, c, b):
            edges[i], edges[j] = (min(a, d), max(a, d)), (min(b, c), max(b, c))
            done += 1
    return _graph(G, edges)


def bound(job) -> tuple:
    """(key, direction, start, r) of one search; start 0 is the network itself, the others connected randomisations."""
    key, G, direction, start, patience = job
    H = G if start == 0 else connected_random_rewire(G, seed=500 + start)
    return key, direction, start, extreme_rewire(H, direction, seed=100 + start, patience_per_edge=patience)[1]["r"]


def assortativity_range(G: nx.Graph, n_random: int = 20, seed: int = 0, patience_per_edge: int = 20,
                        max_attempts_per_edge: int = 5000, swaps_per_edge: int = 10) -> dict:
    """r, r_min, r_max (Zhou-Mondragon) and r_rand (mean over connected randomisations) of a
    connected simple graph, and the position of r in [r_min, r_max]."""
    edges, _, deg = _prepare(G)
    L = len(edges)
    r = assortativity_from_sum(degree_product_sum(edges, deg), deg, L)
    _, hi = extreme_rewire(G, "max", seed, patience_per_edge, max_attempts_per_edge)
    _, lo = extreme_rewire(G, "min", seed, patience_per_edge, max_attempts_per_edge)
    rr = []
    for i in range(n_random):
        H = connected_random_rewire(G, seed=seed + i, swaps_per_edge=swaps_per_edge)
        e, _, dg = _prepare(H)
        rr.append(assortativity_from_sum(degree_product_sum(e, dg), dg, L))
    rr = np.array(rr)
    span = hi["r"] - lo["r"]
    return {"N": G.number_of_nodes(), "L": L, "r": r, "r_min": lo["r"], "r_max": hi["r"],
            "r_rand": float(rr.mean()), "r_rand_sd": float(rr.std(ddof=1)) if n_random > 1 else float("nan"),
            "position": (r - lo["r"]) / span, "position_rand": (rr.mean() - lo["r"]) / span,
            "attempts_max": hi["attempts"], "accepted_max": hi["accepted"], "converged_max": hi["converged"],
            "attempts_min": lo["attempts"], "accepted_min": lo["accepted"], "converged_min": lo["converged"]}


# --------------------------------------------------------------------------- small world
def er_comparison(G: nx.Graph, n_draws: int = 10, seed: int = 0, path_sources: int = 300) -> dict:
    """Average shortest path and clustering of a connected graph against Erdos-Renyi G(N, L) graphs
    with the same N and L (giant component of each draw; path length by BFS from `path_sources`
    random sources, as in metrics.basic_properties), plus the estimate ln N / ln <k>."""
    N, L = G.number_of_nodes(), G.number_of_edges()
    k = 2 * L / N
    paths, clust, giant = [], [], []
    for i in range(n_draws):
        R = nx.gnm_random_graph(N, L, seed=seed + i)
        RG = giant_component(R)
        paths.append(avg_path_length(RG, path_sources))
        clust.append(nx.average_clustering(RG))
        giant.append(RG.number_of_nodes() / N)
    return {"N": N, "L": L, "mean_degree": k,
            "avg_path": avg_path_length(G, path_sources), "clustering": nx.average_clustering(G),
            "avg_path_er": float(np.mean(paths)), "avg_path_er_sd": float(np.std(paths, ddof=1)),
            "clustering_er": float(np.mean(clust)), "clustering_er_sd": float(np.std(clust, ddof=1)),
            "giant_frac_er": float(np.mean(giant)), "avg_path_analytic": float(np.log(N) / np.log(k))}
