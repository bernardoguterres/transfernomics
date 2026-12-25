"""Planted structural shocks (src/planted.py): sizes, preserved degrees and targets."""
import pathlib
import sys

import networkx as nx
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from metrics import avg_path_length, giant_component, path_length, undirected_simple  # noqa: E402
from planted import (SHOCKS, class_of, plant_communities, plant_elite, plant_hub,  # noqa: E402
                     plant_reciprocity, plant_triangles, restrict)


@pytest.fixture
def market():
    """A random directed network with two overlapping coverage subsets."""
    G = nx.DiGraph()
    G.add_nodes_from(range(200))
    for u, v in nx.gnm_random_graph(200, 700, seed=6, directed=True).edges():
        G.add_edge(u, v, weight=float(u + 2 * v + 1), count=1, fee=1.0)
    return G, {"all": None, "tracked": set(range(140)), "balanced": set(range(60, 200))}


@pytest.mark.parametrize("shock", list(SHOCKS))
def test_planted_rewiring_keeps_degrees_in_every_network_and_has_the_stated_size(market, shock):
    G, nets = market
    H, n = SHOCKS[shock](G, 0.04, seed=1, cls=class_of(nets))
    assert n == 14                                            # 4% of 700 links, two per swap
    assert len(set(G.edges) - set(H.edges)) == 28 and H.number_of_edges() == 700
    for keep in nets.values():
        g, h = restrict(G, keep), restrict(H, keep)
        assert dict(g.in_degree()) == dict(h.in_degree()) and dict(g.out_degree()) == dict(h.out_degree())
    if shock != "reciprocity":                                # so the undirected null can be reused as well
        assert dict(undirected_simple(G).degree()) == dict(undirected_simple(H).degree())
    pay = lambda X: {v: d for v, d in X.in_degree(weight="weight")}
    assert pay(G) == pytest.approx(pay(H))                    # every buyer pays what it paid
    assert set(SHOCKS[shock](G, 0.04, seed=1, cls=class_of(nets))[0].edges) == set(H.edges)
    assert SHOCKS[shock](G, 0.0, seed=1)[1] == 0


def test_planted_shocks_move_their_target(market):
    G, _ = market
    pairs = lambda X: sum(X.has_edge(v, u) for u, v in X.edges) // 2
    H, n = plant_reciprocity(G, 0.04, seed=2)
    assert pairs(H) == pairs(G) + n
    triangles = lambda X: sum(nx.triangles(nx.Graph(X.edges)).values()) // 3
    H, n = plant_triangles(G, 0.04, seed=2)
    assert triangles(H) >= triangles(G) + n                   # no existing triangle is opened
    U = nx.Graph(undirected_simple(G).edges())
    com = {x: i for i, c in enumerate(nx.community.louvain_communities(U, seed=1)) for x in c}
    inside = lambda X: sum(com[u] == com[v] for u, v in X.edges)
    H, n = plant_communities(G, 0.04, seed=2)
    assert inside(H) == inside(G) + 2 * n
    elite = {x for x, _ in sorted(U.degree, key=lambda x: -x[1])[:20]}
    core = lambda X: sum(u in elite and v in elite for u, v in X.edges)
    H, n = plant_elite(G, 0.04, seed=2)
    assert core(H) == core(G) + n


def test_planted_hub_adds_the_stated_sales_links(market):
    G, _ = market
    S = {0, 1, 2, 3}
    buys = sum(v in S and u not in S for u, v in G.edges)
    H, n = plant_hub(G, 2, S, seed=3)
    new = set(H.edges) - set(G.edges)
    assert n == 2 * buys == len(new) and set(G.edges) <= set(H.edges)
    assert all(u in S and v not in S for u, v in new)
    assert plant_hub(G, 0, S)[1] == 0


@pytest.mark.parametrize("n_sources", [50, 1000])
def test_fast_path_length_equals_the_main_definition(n_sources):
    U = giant_component(nx.gnm_random_graph(300, 500, seed=8))
    assert path_length(U, n_sources) == pytest.approx(avg_path_length(U, n_sources), rel=1e-12)
