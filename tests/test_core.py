"""Unit tests for the core methods, on small synthetic inputs with known answers.

Run:  python -m pytest -q tests
"""
import pathlib
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from cascade import summarise, trace  # noqa: E402
from clean import CleanConfig, bridge_pseudo, build_youth_map, flag_loans, similar_names, youth_stem  # noqa: E402
from constraints import assortativity_range, connected_random_rewire, er_comparison, extreme_rewire  # noqa: E402
from metrics import gini, group_flows, rich_club_top  # noqa: E402
from nulls import rewire_directed, rewire_undirected, shuffle_weights  # noqa: E402
from temporal import hop_distances, pair_summary  # noqa: E402
from attack import attack, degree_order, failure, giant_curve, robustness  # noqa: E402


# --------------------------------------------------------------------------- null models
@pytest.fixture
def random_digraph():
    G = nx.gnm_random_graph(300, 1200, seed=1, directed=True)
    for u, v in G.edges():
        G[u][v]["weight"] = float(u + v + 1)
    return G


def test_directed_rewiring_preserves_in_and_out_degree(random_digraph):
    H = rewire_directed(random_digraph, seed=3)
    assert dict(H.in_degree()) == dict(random_digraph.in_degree())
    assert dict(H.out_degree()) == dict(random_digraph.out_degree())


def test_directed_rewiring_has_no_self_loops_and_randomises(random_digraph):
    H = rewire_directed(random_digraph, seed=3)
    assert nx.number_of_selfloops(H) == 0
    shared = len(set(H.edges()) & set(random_digraph.edges())) / random_digraph.number_of_edges()
    assert shared < 0.2  # most edges were swapped


def test_directed_rewiring_keeps_weight_multiset(random_digraph):
    H = rewire_directed(random_digraph, seed=3)
    w0 = sorted(d["weight"] for *_, d in random_digraph.edges(data=True))
    w1 = sorted(d["weight"] for *_, d in H.edges(data=True))
    assert w0 == w1


def test_undirected_rewiring_preserves_degree():
    G = nx.gnm_random_graph(200, 800, seed=2)
    H = rewire_undirected(G, seed=5)
    assert dict(H.degree()) == dict(G.degree())
    assert nx.number_of_selfloops(H) == 0
    assert H.number_of_edges() == G.number_of_edges()  # no multi-edges collapsed


def test_rewiring_is_deterministic_given_seed(random_digraph):
    assert set(rewire_directed(random_digraph, seed=9).edges()) == set(rewire_directed(random_digraph, seed=9).edges())


def test_shuffle_weights_keeps_topology():
    G = nx.path_graph(5)
    for i, (u, v) in enumerate(G.edges()):
        G[u][v]["weight"] = float(i)
    H = shuffle_weights(G, seed=1)
    assert set(H.edges()) == set(G.edges())
    assert sorted(d["weight"] for *_, d in H.edges(data=True)) == [0.0, 1.0, 2.0, 3.0]


# --------------------------------------------------------------------------- metrics
def test_gini_extremes():
    assert gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)  # (n-1)/n for one holder of everything


def test_sink_index():
    G = nx.DiGraph()
    G.add_edge("x", "S", weight=90.0, count=3)   # into the group
    G.add_edge("S", "y", weight=10.0, count=1)   # out of the group
    G.add_edge("S", "S2", weight=500.0, count=9)  # internal, ignored
    f = group_flows(G, {"S", "S2"})
    assert f["in_w"] == 90 and f["out_w"] == 10
    assert f["sink_index_w"] == pytest.approx(0.8)
    assert f["sink_index_n"] == pytest.approx(0.5)


def test_rich_club_complete_core():
    G = nx.complete_graph(5)
    G.add_edges_from((i, 100 + i) for i in range(5))  # leaves attached to the core
    assert rich_club_top(G, 5) == pytest.approx(1.0)


# --------------------------------------------------------------------------- structural constraints
@pytest.fixture
def connected_graph():
    G = nx.gnm_random_graph(120, 260, seed=4)
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


@pytest.mark.parametrize("rewire", [lambda G: extreme_rewire(G, "max", seed=1)[0],
                                    lambda G: extreme_rewire(G, "min", seed=1)[0],
                                    lambda G: connected_random_rewire(G, seed=1)],
                         ids=["max", "min", "random"])
def test_constrained_rewiring_keeps_degrees_simple_and_connected(connected_graph, rewire):
    H = rewire(connected_graph)
    assert dict(H.degree()) == dict(connected_graph.degree())
    assert H.number_of_edges() == connected_graph.number_of_edges()  # no multi-edges collapsed
    assert nx.number_of_selfloops(H) == 0
    assert nx.is_connected(H)
    assert set(H.edges()) != set(connected_graph.edges())


def test_extreme_rewiring_tracks_r_and_brackets_random(connected_graph):
    H, info = extreme_rewire(connected_graph, "max", seed=2)
    assert info["converged"]
    assert info["r"] == pytest.approx(nx.degree_assortativity_coefficient(H))  # incremental r is exact
    a = assortativity_range(connected_graph, n_random=5, seed=0)
    assert a["r"] == pytest.approx(nx.degree_assortativity_coefficient(connected_graph))
    assert a["r_min"] <= a["r_rand"] <= a["r_max"]
    assert a["r_min"] <= a["r"] <= a["r_max"]
    assert 0 <= a["position"] <= 1


def test_er_comparison_on_er_graph(connected_graph):
    s = er_comparison(connected_graph, n_draws=3)
    assert s["N"] == connected_graph.number_of_nodes() and s["L"] == connected_graph.number_of_edges()
    assert 0.8 < s["avg_path"] / s["avg_path_er"] < 1.25  # an ER giant component looks like ER


# --------------------------------------------------------------------------- cascade
def _paid(rows):
    d = pd.DataFrame(rows, columns=["src", "dst", "fee", "date", "player_name"])
    d["date"] = pd.to_datetime(d.date)
    return d


A, B, C, D, E = 1, 2, 3, 4, 5  # club ids are integers in the real data


def test_cascade_conserves_money_and_respects_capacity():
    # Seed: B pays A 100. A then buys from C (60) and D (60) within 12 months; C buys from E (30).
    paid = _paid([(A, B, 100.0, "2020-01-01", "seed"),
                  (C, A, 60.0, "2020-03-01", "p1"),
                  (D, A, 60.0, "2020-04-01", "p2"),
                  (E, C, 30.0, "2020-05-01", "p3")])
    f = trace(paid, A, B, 100.0, pd.Timestamp("2020-01-01"), min_amount=0, seed_index=0)
    hop1 = f[f.hop == 1]
    assert hop1.amount.sum() == pytest.approx(100.0)          # A can only spend what it received
    assert set(hop1.receiver) == {C, D}
    assert hop1.set_index("receiver").amount[C] == pytest.approx(50.0)  # split by fee (60:60)
    hop2 = f[f.hop == 2]
    assert hop2.amount.sum() == pytest.approx(30.0)           # C's purchase capped at its fee
    for idx, g in f[f.hop > 0].groupby("idx"):
        assert g.amount.sum() <= paid.loc[idx, "fee"] + 1e-9   # no purchase funded beyond its fee
    s = summarise(f)
    assert s["clubs_reached"] == 3 and s["multiplier"] == pytest.approx(1.3)


def test_cascade_ignores_purchases_before_receipt_and_after_horizon():
    paid = _paid([(A, B, 100.0, "2020-01-01", "seed"),
                  (C, A, 50.0, "2019-12-01", "before"),
                  (D, A, 50.0, "2023-01-01", "after horizon")])
    f = trace(paid, A, B, 100.0, pd.Timestamp("2020-01-01"), min_amount=0, seed_index=0)
    assert (f.hop > 0).sum() == 0
    f2 = trace(paid, A, B, 100.0, pd.Timestamp("2020-01-01"), min_amount=0, seed_index=0, lead_days=60)
    assert set(f2[f2.hop == 1].receiver) == {C}               # lead time admits the earlier purchase


# --------------------------------------------------------------------------- cleaning
def _raw(rows):
    d = pd.DataFrame(rows, columns=["player_id", "transfer_date", "from_club_id", "from_club_name",
                                    "to_club_id", "to_club_name", "transfer_fee"])
    d["transfer_date"] = pd.to_datetime(d.transfer_date)
    d["transfer_season"] = "22/23"
    d["market_value_in_eur"] = np.nan
    d["player_name"] = "p"
    return d


def test_free_agent_bridging():
    t = _raw([(1, "2022-11-22", 10, "Man Utd", 0, "Without Club", np.nan),
              (1, "2023-01-01", 0, "Without Club", 20, "Al-Nassr", np.nan),
              (2, "2020-07-01", 30, "X", 0, "Without Club", np.nan),
              (2, "2022-07-01", 0, "Without Club", 40, "Y", np.nan)])  # gap > 12 months
    out = bridge_pseudo(t, 365, enabled=True)
    assert len(out) == 1
    r = out.iloc[0]
    assert (r.from_club_name, r.to_club_name, bool(r.bridged)) == ("Man Utd", "Al-Nassr", True)
    assert len(bridge_pseudo(t, 365, enabled=False)) == 0


def test_loan_detection():
    t = _raw([(1, "2023-01-11", 1, "Atlético", 2, "Chelsea", 0.0),      # loan out
              (1, "2023-06-30", 2, "Chelsea", 1, "Atlético", 0.0),      # loan return
              (1, "2024-08-21", 1, "Atlético", 2, "Chelsea", 52e6),     # permanent, paid
              (2, "2018-07-01", 3, "A", 4, "B", 0.0),                    # free transfer...
              (2, "2021-07-01", 4, "B", 3, "A", 0.0)])                  # ...back after 3 years: not a loan
    out = flag_loans(t, CleanConfig())
    flags = out.sort_values(["player_id", "transfer_date"]).is_loan.tolist()
    assert flags == [True, True, False, False, False]


@pytest.mark.parametrize("name,stem", [("Man City U18", "Man City"), ("Benfica B", "Benfica"),
                                       ("Barça U19", "Barça"), ("Paris SG Youth", "Paris SG"),
                                       ("Jong Ajax", "Ajax"), ("Rennes Jugend", "Rennes"),
                                       ("Barcelona", None), ("Bournemouth", None)])
def test_youth_stem(name, stem):
    assert youth_stem(name) == stem


@pytest.mark.parametrize("a,b,expected", [("FC Bayern", "Bayern Munich", True), ("Barça", "Barcelona", True),
                                          ("AZ", "AZ Alkmaar", True), ("Sabadell", "Barcelona", False),
                                          ("Real Betis", "Real Madrid", False), ("FC Porto", "FC Twente", False)])
def test_similar_names(a, b, expected):
    assert similar_names(a, b) == expected


def test_youth_map_passes():
    """Exact stem, main partner with a name match, chains, a senior guard, and no merge of an
    independent feeder club whose name does not match."""
    rows = []
    for i in range(6):   # reserve side whose parent has a different name
        rows.append((100 + i, "2020-07-01", 11, "FC Bayern II", 10, "Bayern Munich", 0.0))
    for i in range(6):   # youth -> reserve chain
        rows.append((200 + i, "2019-07-01", 12, "FC Bayern U19", 11, "FC Bayern II", 0.0))
    for i in range(3):   # independent feeder club trading mostly with one big club, in both directions,
        rows.append((300 + i, "2020-07-01", 13, "Sabadell U19", 20, "Barcelona", 0.0))   # but with no
        rows.append((310 + i, "2019-07-01", 20, "Barcelona", 13, "Sabadell U19", 0.0))   # name match
    for i in range(4):
        rows.append((320 + i, "2020-07-01", 13, "Sabadell U19", 30 + i, f"Club {i}", 0.0))
    rows.append((400, "2020-07-01", 14, "Benfica B", 15, "Benfica", 0.0))
    rows.append((401, "2020-07-01", 16, "Willem II", 15, "Benfica", 0.0))
    t = _raw(rows)
    mapping, report = build_youth_map(t, senior_ids={16})
    assert mapping[11] == 10 and mapping[12] == 10 and mapping[14] == 15
    assert 13 not in mapping and 16 not in mapping and 16 not in set(report.club_id)


# --------------------------------------------------------------------------- temporal paths
def test_time_respecting_paths_need_increasing_dates():
    """0->1 on day 1, 1->2 on day 2 form a temporal path; 2->3 on day 1 comes too early to extend it.
    Statically all of 0..3 are joined. A same-day continuation (1->4 on day 1) is not allowed."""
    src = np.array([0, 1, 2, 1])
    dst = np.array([1, 2, 3, 4])
    t = np.array([1, 2, 1, 1])
    D = hop_distances(src, dst, t, 5)
    assert D[0, 1] == 1 and D[0, 2] == 2 and D[1, 2] == 1
    assert D[0, 3] == 0 and D[1, 3] == 0 and D[0, 4] == 0   # too early / same day: unreachable
    S = hop_distances(src, dst, None, 5)
    assert S[0, 3] == 3 and S[0, 4] == 2
    r = pair_summary(D)
    reached = 5                                              # (0,1) (0,2) (1,2) (1,4) (2,3)
    assert r["reach"] == pytest.approx(reached / 20)
    assert r["efficiency"] == pytest.approx((1 + 0.5 + 1 + 1 + 1) / 20)
    assert pair_summary(D, np.array([0, 1, 2]))["reach"] == pytest.approx(3 / 6)


def test_temporal_reach_never_exceeds_static():
    rng = np.random.default_rng(0)
    src, dst = rng.integers(0, 40, 200), rng.integers(0, 40, 200)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    t = rng.integers(0, 30, len(src))
    D, S = hop_distances(src, dst, t, 40), hop_distances(src, dst, None, 40)
    assert ((D > 0) <= (S > 0)).all()
    assert (D[D > 0] >= S[D > 0]).all()   # a temporal path is never shorter than the static one


# --------------------------------------------------------------------------- removal simulation
def test_giant_curve_matches_brute_force():
    G = nx.gnm_random_graph(80, 120, seed=4)
    order = degree_order(G, np.random.default_rng(0))
    curve = giant_curve(G, order)
    brute = [max((len(c) for c in nx.connected_components(G.subgraph(order[q:]))), default=0) / 80
             for q in range(81)]
    assert np.allclose(curve, brute)


def test_star_falls_apart_when_hub_removed_first():
    S = nx.star_graph(9)  # hub 0 and 9 leaves
    a = attack(S)
    assert a[0] == 1.0 and a[1] == pytest.approx(0.1)
    assert robustness(a) == pytest.approx(0.1 * 9 / 10)  # one club left in each of the 9 remaining steps
    assert robustness(failure(S)) > robustness(a)
    with pytest.raises(ValueError):
        giant_curve(S, [0, 1, 2])



# --------------------------------------------------------------------------- calibrated step test
from steptest import bh, calibrated, joint_pvalues, null_steps, pvalues, step  # noqa: E402


@pytest.mark.parametrize("method", ["changes", "levels"])
def test_null_steps_observed_match_step(method):
    y = pd.Series([1.0, 3.0, 2.0, 7.0, 4.0, 6.0], index=range(2014, 2020))
    obs, null = null_steps(pd.DataFrame({"a": y}), [2016, 2017, 2018], method, n_perm=10)
    assert null.shape == (10, 3, 1)
    if method == "changes":
        for t in (2016, 2017, 2018):
            assert obs.loc[t, "a"] == pytest.approx(step(y, t))
    else:  # deviation from the linear trend: the trend adds 2 * slope to every step
        slope = np.polyfit(np.arange(6), y.values, 1)[0]
        assert obs.loc[2017, "a"] == pytest.approx(step(y, 2017) - 2 * slope)


@pytest.mark.parametrize("method", ["changes", "levels"])
def test_step_pvalues_calibrated_under_their_null(method):
    rng = np.random.default_rng(3)
    ps = []
    for r in range(300):
        e = rng.normal(size=12)
        y = pd.Series(np.cumsum(e) if method == "changes" else 0.3 * np.arange(12) + e, index=range(2014, 2026))
        obs, null = null_steps(pd.DataFrame({"a": y}), [2019], method, n_perm=300, seed=r)
        ps.append(pvalues(obs, null).iloc[0, 0])
    ps = np.array(ps)
    assert abs((ps <= 0.10).mean() - 0.10) < 0.05 and abs((ps <= 0.5).mean() - 0.5) < 0.09


def test_single_season_jump_cannot_reach_small_p_under_changes_null():
    y = pd.Series([0, 0.1, -0.1, 0.05, 0, 5, 5.1, 4.9, 5, 5.05, 4.95, 5.0], index=range(2014, 2026))
    obs, null = null_steps(pd.DataFrame({"a": y}), [2019], "changes", n_perm=4000, seed=1)
    assert pvalues(obs, null).iloc[0, 0] > 0.03  # the jump lands in the middle in about 1 shuffle in 11


def test_calibrated_detects_a_sustained_step():
    y = pd.Series([0, 0.1, -0.1, 0.05, 2, 5, 8, 8.1, 7.9, 8.05, 7.95, 8.0], index=range(2014, 2026))
    panel = pd.DataFrame({"a": y, "b": -y})
    pc, pl, p, joint = calibrated(panel, [2019], {"both": ["a", "b"]}, n_perm=3000, seed=1)
    assert (p.iloc[0] < 0.05).all() and (p >= pc).all().all() and (p >= pl).all().all()
    assert joint.loc[2019, "both"] < 0.05


def test_bh_known_values():
    q = bh([0.01, 0.04, 0.03, 0.5])
    assert q == pytest.approx([0.04, 0.0533333, 0.0533333, 0.5], rel=1e-4)
