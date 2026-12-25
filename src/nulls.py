"""Degree-preserving null models (Maslov & Sneppen 2002).

`rewire_directed` keeps every node's in- and out-degree exactly; `rewire_undirected`
keeps every node's degree. Both forbid self-loops and multi-edges. Implemented on edge
arrays because networkx's swap functions are too slow for the thousands of
randomisations used here. Weights can be reshuffled across the rewired edges
(`shuffle_weights`), which is the null used for weighted rich-club coefficients.
"""
from __future__ import annotations

from typing import Callable

import networkx as nx
import numpy as np


def _swap(edges: list[tuple[int, int]], n_swaps: int, rng: np.random.Generator, directed: bool):
    E = len(edges)
    present = set(edges) if directed else {frozenset(e) for e in edges}
    picks = rng.integers(0, E, size=(n_swaps * 3, 2))
    flips = rng.random(n_swaps * 3) < 0.5
    done = 0
    for (i, j), flip in zip(picks, flips):
        if done >= n_swaps:
            break
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if not directed and flip:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        e1, e2 = (a, d), (c, b)
        k1, k2 = (e1, e2) if directed else (frozenset(e1), frozenset(e2))
        if k1 in present or k2 in present:
            continue
        o1, o2 = (edges[i], edges[j]) if directed else (frozenset(edges[i]), frozenset(edges[j]))
        present.discard(o1)
        present.discard(o2)
        present.add(k1)
        present.add(k2)
        edges[i], edges[j] = e1, e2
        done += 1
    return edges


def rewire_directed(G: nx.DiGraph, seed: int = 0, swaps_per_edge: int = 10) -> nx.DiGraph:
    rng = np.random.default_rng(seed)
    edges = [(u, v) for u, v in G.edges() if u != v]
    w = np.array([G[u][v].get("weight", 1.0) for u, v in edges])
    edges = _swap(edges, swaps_per_edge * len(edges), rng, directed=True)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_weighted_edges_from((u, v, x) for (u, v), x in zip(edges, w))
    return H


def rewire_undirected(G: nx.Graph, seed: int = 0, swaps_per_edge: int = 10) -> nx.Graph:
    rng = np.random.default_rng(seed)
    edges = [(u, v) for u, v in G.edges() if u != v]
    w = np.array([G[u][v].get("weight", 1.0) for u, v in edges])
    edges = _swap(edges, swaps_per_edge * len(edges), rng, directed=False)
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_weighted_edges_from((u, v, x) for (u, v), x in zip(edges, w))
    return H


def shuffle_weights(G, seed: int = 0):
    rng = np.random.default_rng(seed)
    H = G.copy()
    w = np.array([d["weight"] for _, _, d in H.edges(data=True)])
    rng.shuffle(w)
    for (u, v), x in zip(H.edges(), w):
        H[u][v]["weight"] = float(x)
    return H


def null_distribution(G, metric: Callable, n: int = 100, seed: int = 0, directed: bool = True,
                      swaps_per_edge: int = 10) -> np.ndarray:
    rew = rewire_directed if directed else rewire_undirected
    return np.array([metric(rew(G, seed=seed + i, swaps_per_edge=swaps_per_edge)) for i in range(n)])


def zscore(observed: float, null: np.ndarray) -> float:
    sd = null.std(ddof=1)
    return float((observed - null.mean()) / sd) if sd > 0 else float("nan")
