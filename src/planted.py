"""Planted structural shocks of known size: the positive control for the step test (notebook 15).

Four shocks keep every club's number of sellers and buyers and change only who trades with whom. A swap
turns two links a->b, c->d into a->d, c->b, and is accepted only if

* the clubs that change places belong to the same coverage class (tracked or not, in the balanced panel or
  not), so the degrees are also kept inside the tracked-only network and inside the balanced panel;
* neither old link is reciprocated and no new two-way pair appears by accident (`plant_reciprocity` makes them
  on purpose), so the degrees of the undirected projection are kept as well.

The degree-preserving null of the observed network is then also the null of the planted network, exactly, in
all three networks, and need not be drawn again. The shock size f is the share of the season's links that is
rewired; each swap rewires two links, and no link is rewired twice.

`plant_hub` is different: it adds links, so degrees change and the null has to be drawn again.
"""
from __future__ import annotations

from typing import Callable, Iterable

import networkx as nx
import numpy as np

from metrics import giant_share, path_length, rich_club_top, undirected_simple
from nulls import rewire_directed, rewire_undirected

Z_METRICS = ["reciprocity", "clustering", "assortativity", "rich_club20", "modularity", "avg_path", "giant_frac"]
UNDIRECTED_NULL = ["rich_club20", "modularity"]
DIRECTED_NULL = [m for m in Z_METRICS if m not in UNDIRECTED_NULL]


# ------------------------------------------------------------------ measurement (as in notebooks 04 and 05)
def restrict(G: nx.DiGraph, keep: set | None = None) -> nx.DiGraph:
    """The links among `keep` (all links if None), in the sorted order in which `build_graph` adds them, so
    that seeded steps (Louvain, path sources, null swaps) match those of the main analysis."""
    H = nx.DiGraph()
    H.add_edges_from((u, v, G[u][v]) for u, v in sorted(G.edges) if keep is None or (u in keep and v in keep))
    return H


def modularity(U: nx.Graph, seed: int = 1) -> float:
    return nx.community.modularity(U, nx.community.louvain_communities(U, seed=seed))


def raw_metrics(G: nx.DiGraph) -> dict:
    """The seven topology metrics of the panel, before the comparison with the null."""
    U = undirected_simple(G)
    Uu = nx.Graph(U.edges())
    return {"reciprocity": nx.reciprocity(G), "clustering": nx.average_clustering(Uu),
            "assortativity": nx.degree_assortativity_coefficient(Uu), "rich_club20": rich_club_top(Uu, 20),
            "modularity": modularity(Uu), "avg_path": path_length(U), "giant_frac": giant_share(U)}


def null_draws(G: nx.DiGraph, seeds: Iterable[int], directed: bool = True, undirected: bool = True) -> dict:
    """Metric values of degree-preserving randomisations, one per seed (same null per metric as notebook 04)."""
    Uu = nx.Graph(undirected_simple(G).edges())
    out = {m: [] for m in (DIRECTED_NULL if directed else []) + (UNDIRECTED_NULL if undirected else [])}
    for i in seeds:
        if directed:
            h = rewire_directed(G, seed=i)
            hu = nx.Graph(undirected_simple(h).edges())
            out["reciprocity"].append(nx.reciprocity(h))
            out["clustering"].append(nx.average_clustering(hu))
            out["assortativity"].append(nx.degree_assortativity_coefficient(hu))
            out["avg_path"].append(path_length(hu))
            out["giant_frac"].append(giant_share(hu))
        if undirected:
            hu = rewire_undirected(Uu, seed=i)
            out["rich_club20"].append(rich_club_top(hu, 20))
            out["modularity"].append(modularity(hu, seed=i))
    return out


# ------------------------------------------------------------------ degree-preserving shocks
def _swap(H, e1, e2, frozen, cls, allow_pair=False) -> bool:
    """a->b, c->d become a->d, c->b if every condition of the module docstring holds. Each buyer keeps the
    fee it pays, so only sellers' income changes. `allow_pair`: a->d may answer an existing d->a."""
    (a, b), (c, d) = e1, e2
    if len({a, b, c, d}) < 4 or e1 in frozen or e2 in frozen or cls(a) != cls(c) or cls(b) != cls(d):
        return False
    if H.has_edge(b, a) or H.has_edge(d, c) or H.has_edge(a, d) or H.has_edge(c, b) or H.has_edge(b, c):
        return False
    if H.has_edge(d, a) and not allow_pair:
        return False
    at1, at2 = dict(H[a][b]), dict(H[c][d])
    H.remove_edges_from([e1, e2])
    H.add_edge(a, d, **at2)
    H.add_edge(c, b, **at1)
    frozen.update([(a, d), (c, b)])
    return True


def _make_link(H, u, v, frozen, cls, rng, removable: Callable = lambda e: True, allow_pair=False) -> bool:
    """Create u->v by swapping one of u's sales with one of v's purchases (random valid choice)."""
    outs = [e for e in H.out_edges(u) if e not in frozen and removable(e)]
    ins = [e for e in H.in_edges(v) if e not in frozen and removable(e)]
    pairs = [(e1, e2) for e1 in outs for e2 in ins]
    return any(_swap(H, *pairs[i], frozen, cls, allow_pair) for i in rng.permutation(len(pairs)))


def _n_swaps(G, f):
    return int(round(f * G.number_of_edges() / 2))


def plant_reciprocity(G, f, seed=0, cls: Callable = lambda n: 0):
    """Two-way trading: each swap answers a one-way link a->b with b->a."""
    rng, H, frozen, done = np.random.default_rng(seed), G.copy(), set(), 0
    edges = sorted(G.edges)
    for i in rng.permutation(len(edges)):
        if done >= _n_swaps(G, f):
            break
        a, b = edges[i]
        if not H.has_edge(a, b) or H.has_edge(b, a) or (a, b) in frozen:
            continue
        frozen.add((a, b))  # the link being answered must not be the one that is swapped away
        if _make_link(H, b, a, frozen, cls, rng, allow_pair=True):
            done += 1
        else:
            frozen.discard((a, b))
    return H, done


def plant_triangles(G, f, seed=0, cls: Callable = lambda n: 0, max_tries=200):
    """Closed triangles: each swap links two clubs that share a partner, using links outside any triangle."""
    rng, H, frozen, done = np.random.default_rng(seed), G.copy(), set(), 0
    nb = lambda n: set(H.successors(n)) | set(H.predecessors(n))
    removable = lambda e: not (nb(e[0]) & nb(e[1]))
    nodes = sorted(G.nodes)
    k = np.array([len(nb(n)) for n in nodes], float)
    w = k * (k - 1) / (k * (k - 1)).sum()  # a wedge a-b-c picked uniformly has centre b with this weight
    target = _n_swaps(G, f)
    for b in rng.choice(len(nodes), size=max_tries * max(target, 1), p=w):
        if done >= target:
            break
        around = sorted(nb(nodes[b]))
        if len(around) < 2:
            continue
        a, c = rng.choice(around, 2, replace=False)
        if H.has_edge(a, c) or H.has_edge(c, a):
            continue
        wedge = {e for x in (a, c) for e in ((x, nodes[b]), (nodes[b], x)) if H.has_edge(*e)}
        fresh = wedge - frozen
        frozen |= fresh  # keep the wedge while closing it
        if _make_link(H, a, c, frozen, cls, rng, removable):
            done += 1
        else:
            frozen -= fresh
    return H, done


def plant_communities(G, f, seed=0, cls: Callable = lambda n: 0):
    """Tighter blocs: links A->B and B->A between two Louvain communities become A->A and B->B."""
    rng, H, frozen, done = np.random.default_rng(seed), G.copy(), set(), 0
    com = {n: i for i, c in enumerate(nx.community.louvain_communities(
        nx.Graph(undirected_simple(G).edges()), seed=1)) for n in c}
    between = [e for e in sorted(G.edges) if com[e[0]] != com[e[1]]]
    between = [between[i] for i in rng.permutation(len(between))]
    by_pair = {}
    for e in between:
        by_pair.setdefault((com[e[0]], com[e[1]]), []).append(e)
    for e1 in between:
        if done >= _n_swaps(G, f):
            break
        if H.has_edge(*e1) and e1 not in frozen:
            back = [e for e in by_pair.get((com[e1[1]], com[e1[0]]), []) if e not in frozen and H.has_edge(*e)]
            done += any(_swap(H, e1, e2, frozen, cls) for e2 in back)
    return H, done


def plant_elite(G, f, seed=0, cls: Callable = lambda n: 0, top=20):
    """A denser elite: each swap links two of the `top` clubs with most partners, using links that go outside."""
    rng, H, frozen, done = np.random.default_rng(seed), G.copy(), set(), 0
    Uu = nx.Graph(undirected_simple(G).edges())
    elite = [n for n, _ in sorted(Uu.degree, key=lambda x: -x[1])[:top]]
    E = set(elite)
    removable = lambda e: not (e[0] in E and e[1] in E)
    pairs = [(u, v) for u in elite for v in elite if u != v]
    for i in rng.permutation(len(pairs)):
        if done >= _n_swaps(G, f):
            break
        u, v = pairs[i]
        if not H.has_edge(u, v) and not H.has_edge(v, u):
            done += _make_link(H, u, v, frozen, cls, rng, removable)
    return H, done


# ------------------------------------------------------------------ hub shock
def plant_hub(G, f, members: set, seed=0):
    """`members` (the Saudi clubs) become a hub: for every link they buy through, f new links on which they sell
    to clubs outside the group. Sellers are drawn in proportion to their purchases from outside, buyers in
    proportion to the number of clubs they already buy from. Returns the graph and the links added."""
    rng, H = np.random.default_rng(seed), G.copy()
    bought = [v for u, v in sorted(G.edges) if v in members and u not in members]
    n_new = int(round(f * len(bought)))
    buyers = [n for n in sorted(G.nodes) if n not in members and G.in_degree(n) > 0]
    p = np.array([G.in_degree(n) for n in buyers], float)
    p /= p.sum()
    fee = float(np.median([G[u][v]["weight"] for u, v in G.edges if v in members])) if bought else 0.0
    order = [bought[i] for r in range(int(np.ceil(f)) + 1) for i in rng.permutation(len(bought))][:n_new]
    done = 0
    for s in order:
        for j in rng.choice(len(buyers), size=100, p=p):
            if not H.has_edge(s, buyers[j]):
                H.add_edge(s, buyers[j], weight=fee, count=1, fee=fee)
                done += 1
                break
    return H, done


SHOCKS = {"reciprocity": plant_reciprocity, "clustering": plant_triangles, "modularity": plant_communities,
          "rich_club20": plant_elite}


# ------------------------------------------------------------------ one planted season, measured in every network
def class_of(nets: dict) -> Callable:
    """Coverage class of a club: which of the restricted networks it belongs to."""
    sets = [k for k in nets.values() if k is not None]
    return lambda n: tuple(n in k for k in sets)


def measure(G: nx.DiGraph, nets: dict, null_seeds: Iterable[int] = (), directed: bool = False) -> dict:
    """Raw metrics of G in each network and, if `null_seeds` is given, fresh null draws (the undirected null,
    and the directed one if `directed`)."""
    out = {}
    for name, keep in nets.items():
        g = restrict(G, keep)
        out[name] = {"raw": raw_metrics(g), "null": null_draws(g, null_seeds, directed=directed) if null_seeds else {}}
    return out


def planted_cell(G, shock: str, f: float, seed: int, nets: dict, members: set | None = None,
                 null_seeds: Iterable[int] = ()) -> dict:
    """Plant one shock in one season and measure it. `links` is the number of links rewired or added."""
    if shock == "hub":
        H, n = plant_hub(G, f, members, seed)
        # only the networks that got new links need a new null
        new = {k: v for k, v in nets.items() if set(restrict(H, v).edges) != set(restrict(G, v).edges)}
        same = {k: v for k, v in nets.items() if k not in new}
        return {"links": n, "full": True, "graph": H,
                "nets": {**measure(H, new, null_seeds, directed=True), **measure(H, same)}}
    H, n = SHOCKS[shock](G, f, seed, class_of(nets))
    return {"links": 2 * n, "full": n == _n_swaps(G, f),
            "nets": measure(H, nets, null_seeds if shock == "reciprocity" else ()), "graph": None}
