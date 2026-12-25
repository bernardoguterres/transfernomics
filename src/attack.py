"""Removal simulations: how the giant component shrinks as clubs are removed.

Clubs are removed one at a time in a given order (highest degree first for a targeted attack, a
random order for random failure) and the size of the largest connected component is recorded after
each removal. The curve is computed in reverse with union-find: clubs are added back in the reverse
of the removal order, so the whole curve costs one pass over the links instead of one
connected-components search per removal.

The robustness of a network to an order of removal is R = (1/N) * sum_{q=1..N} s(q), where s(q) is
the share of the N clubs in the largest component after the first q removals; R lies between 1/N
and 1/2, and a lower R means the network falls apart sooner.
"""
from __future__ import annotations

import networkx as nx
import numpy as np


def giant_curve(U: nx.Graph, order) -> np.ndarray:
    """s[q] for q = 0..N: share of all N clubs in the largest component after removing order[:q]."""
    order = list(order)
    n = len(order)
    if set(order) != set(U.nodes) or len(set(order)) != n:
        raise ValueError("order must list every node exactly once")
    pos = {u: i for i, u in enumerate(order)}
    nbrs = [[pos[v] for v in U[u] if v != u] for u in order]
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    s = np.zeros(n + 1)
    best = 0
    for i in range(n - 1, -1, -1):  # after this step, clubs order[i:] are present
        best = max(best, 1)
        for j in nbrs[i]:
            if j > i:
                a, b = find(i), find(j)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    best = max(best, int(size[a]))
        s[i] = best
    return s / n


def degree_order(U: nx.Graph, rng: np.random.Generator) -> list:
    """Clubs by decreasing degree (number of partners); ties are broken at random."""
    nodes = list(U.nodes)
    deg = np.array([U.degree(u) for u in nodes])
    tie = rng.random(len(nodes))
    return [nodes[i] for i in np.lexsort((tie, -deg))]


def robustness(curve: np.ndarray) -> float:
    """R = mean of s(q) over q = 1..N."""
    return float(curve[1:].mean())


def attack(U: nx.Graph, seeds=range(10)) -> np.ndarray:
    """Mean targeted-attack curve over random tie-breaks."""
    return np.mean([giant_curve(U, degree_order(U, np.random.default_rng(s))) for s in seeds], axis=0)


def failure(U: nx.Graph, seeds=range(50)) -> np.ndarray:
    """Mean random-failure curve over random removal orders."""
    nodes = list(U.nodes)
    return np.mean([giant_curve(U, np.random.default_rng(s).permutation(nodes)) for s in seeds], axis=0)
