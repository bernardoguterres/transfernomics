"""Extra tests: end-to-end cleaning, link direction, null-model uniformity, exact optima and brute-force checks."""
import itertools
import pathlib
import sys
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from cascade import benchmark_sales, trace  # noqa: E402
from clean import SNAPSHOT, clean  # noqa: E402
from constraints import assortativity_from_sum, extreme_rewire  # noqa: E402
from metrics import avg_path_length, undirected_simple, weighted_rich_club_top  # noqa: E402
from networks import balanced_panel, build_graph  # noqa: E402
from nulls import rewire_directed, zscore  # noqa: E402
from steptest import joint_pvalues, null_steps  # noqa: E402
from temporal import hop_distances  # noqa: E402


def _raw_tables(rows, tracked=()):
    t = pd.DataFrame(rows, columns=["player_id", "transfer_date", "transfer_season", "from_club_id", "from_club_name",
                                    "to_club_id", "to_club_name", "transfer_fee"])
    t["market_value_in_eur"], t["player_name"] = np.nan, "p"
    return {"transfers": t, "clubs": pd.DataFrame({"club_id": list(tracked)})}


def test_loan_whose_return_is_scheduled_after_the_snapshot_is_removed():
    back = (SNAPSHOT + pd.Timedelta(days=178)).strftime("%Y-%m-%d")
    out = (SNAPSHOT - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    t, info = clean(raw=_raw_tables([(1, out, "25/26", 1, "Alpha", 2, "Beta", 0.0),
                                     (1, back, "26/27", 2, "Beta", 1, "Alpha", 0.0),
                                     (2, out, "25/26", 1, "Alpha", 2, "Beta", 5e6)]))
    assert t.player_id.tolist() == [2]           # the loan is not counted as a permanent move
    assert (t.date <= SNAPSHOT).all()


def test_clean_end_to_end():
    t, info = clean(raw=_raw_tables([
        (1, "2022-11-22", "22/23", 1, "Alpha", 515, "Without Club", 0.0),     # bridged: Alpha -> Beta
        (1, "2023-01-01", "22/23", 515, "Without Club", 2, "Beta", 0.0),
        (2, "2020-07-01", "20/21", 11, "Alpha U19", 1, "Alpha", 0.0),         # internal promotion: dropped
        (3, "2021-01-10", "20/21", 1, "Alpha", 2, "Beta", 1e6),               # loan and return: dropped
        (3, "2021-06-30", "20/21", 2, "Beta", 1, "Alpha", 0.0),
        (4, "2019-07-01", "19/20", 11, "Alpha U19", 2, "Beta", 3e6)]))        # youth side sells: parent sells
    got = {(r.player_id, r.src, r.dst, r.season, r.paid, r.bridged) for r in t.itertuples()}
    assert got == {(1, 1, 2, 2022, False, True), (4, 1, 2, 2019, True, False)}


def test_build_graph_points_from_seller_to_buyer_and_sums_weights():
    d = pd.DataFrame({"player_id": [1, 2, 3], "season": [2020, 2020, 2020], "src": [1, 1, 2], "dst": [2, 2, 1],
                      "from_name": "x", "to_name": "y", "fee": [5.0, 7.0, np.nan], "paid": [True, True, False]})
    P, M = build_graph(d, [2020], "paid"), build_graph(d, [2020], "movement")
    assert list(P.edges) == [(1, 2)] and P[1][2]["weight"] == 12.0 and P[1][2]["count"] == 2
    assert M[1][2]["weight"] == 2 and M[2][1]["weight"] == 1
    assert undirected_simple(M)[1][2]["weight"] == 3


def test_directed_rewiring_samples_all_graphs_uniformly():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    nodes, pairs = range(4), [(i, j) for i in range(4) for j in range(4) if i != j]
    valid = [e for e in itertools.combinations(pairs, 5)
             if all(sum(x[1] == v for x in e) == G.in_degree(v) and sum(x[0] == v for x in e) == G.out_degree(v)
                    for v in nodes)]
    n = 2100
    seen = Counter(frozenset(rewire_directed(G, seed=i).edges()) for i in range(n))
    assert set(seen) == {frozenset(e) for e in valid}
    exp = n / len(valid)
    assert sum((c - exp) ** 2 / exp for c in seen.values()) < 22.5          # chi2, 6 d.o.f., p = 0.001


def test_temporal_hops_match_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        s, d, t = rng.integers(0, 7, 22), rng.integers(0, 7, 22), rng.integers(0, 10, 22)
        s, d, t = s[s != d], d[s != d], t[s != d]
        B = np.zeros((7, 7), int)
        for src in range(7):
            front = {(src, -1)}
            for h in range(1, 8):
                front = {(b, x) for a, b, x in zip(s, d, t) for u, tu in front if a == u and x > tu}
                for v, _x in front:
                    if v != src and B[src, v] == 0:
                        B[src, v] = h
        assert (hop_distances(s, d, t, 7) == B).all()


def test_extreme_rewiring_reaches_the_exact_optimum_on_a_small_graph():
    G = nx.gnm_random_graph(7, 8, seed=1)
    assert nx.is_connected(G)
    deg, best = dict(G.degree()), []
    for e in itertools.combinations(itertools.combinations(range(7), 2), 8):
        c = Counter(itertools.chain(*e))
        if all(c[v] == deg[v] for v in range(7)) and nx.is_connected(nx.Graph(e)):
            best.append(sum(deg[a] * deg[b] for a, b in e))
    assert extreme_rewire(G, "max", 0, 100)[1]["r"] == pytest.approx(assortativity_from_sum(max(best), deg, 8))
    assert extreme_rewire(G, "min", 0, 100)[1]["r"] == pytest.approx(assortativity_from_sum(min(best), deg, 8))


def test_path_length_uses_only_the_giant_component():
    G = nx.path_graph(5)
    G.add_edge(10, 11)
    assert avg_path_length(G) == pytest.approx(nx.average_shortest_path_length(nx.path_graph(5)))


def test_weighted_rich_club_and_zscore_known_values():
    U = nx.Graph()
    U.add_weighted_edges_from([("a", "b", 6.0), ("a", "c", 10.0), ("b", "d", 5.0)])
    assert weighted_rich_club_top(U, 2) == pytest.approx(6 / 10)            # a-b against the largest fee
    assert zscore(5.0, np.array([1.0, 2.0, 3.0])) == pytest.approx(3.0)     # sample sd (ddof = 1)


def test_cascade_shares_capacity_between_packets_and_skips_same_day_purchases():
    d = pd.DataFrame([(1, 2, 100.0, "2020-01-01"), (3, 1, 50.0, "2020-02-01"), (4, 1, 50.0, "2020-02-01"),
                      (5, 3, 60.0, "2020-03-01"), (3, 4, 50.0, "2020-02-15"), (6, 1, 40.0, "2020-01-01")],
                     columns=["src", "dst", "fee", "date"]).assign(player_name="p")
    d["date"] = pd.to_datetime(d.date)
    f = trace(d, 1, 2, 100.0, d.date[0], min_amount=0, seed_index=0)
    assert 5 not in set(f.idx)                                              # bought on the day of the sale
    assert f[f.idx == 3].amount.tolist() == [50.0, 10.0]                    # club 3 is paid twice, 60 funded once


def test_benchmark_sales_need_a_complete_follow_up():
    p = pd.DataFrame({"season": [2022, 2023], "fee": [1.0, 2.0], "date": pd.to_datetime(["2022-08-01", "2023-08-01"])})
    assert benchmark_sales(p, pd.Timestamp("2026-06-01")).season.tolist() == [2022]


def test_joint_pvalue_is_calibrated_for_correlated_metrics():
    rng, ps = np.random.default_rng(5), []
    for r in range(200):
        e = rng.normal(size=12)
        y = pd.DataFrame({"a": np.cumsum(e), "b": np.cumsum(e + 0.1 * rng.normal(size=12))}, index=range(2014, 2026))
        ps.append(joint_pvalues(*null_steps(y, [2019], "changes", 200, seed=r)).iloc[0])
    assert abs((np.array(ps) <= 0.2).mean() - 0.2) < 0.09


def test_balanced_panel_counts_only_the_study_seasons():
    rows = [(1, 2, s, True) for s in range(2014, 2024)]                     # 10 study seasons: in
    rows += [(3, 4, s, True) for s in list(range(2004, 2014)) + [2014, 2026]]  # 12 seasons, 1 in the study: out
    rows += [(5, 6, s, s < 2023) for s in range(2014, 2026)]                # 9 paid seasons, 12 active: out
    assert balanced_panel(pd.DataFrame(rows, columns=["src", "dst", "season", "paid"])) == {1, 2}


def test_active_clubs_scales_the_ten_of_twelve_rule_to_a_longer_period():
    from history import active_clubs
    d = pd.DataFrame([(1, 2, s, True) for s in range(2009, 2023)] + [(3, 4, s, True) for s in range(2009, 2022)],
                     columns=["src", "dst", "season", "paid"])
    assert active_clubs(d, list(range(2009, 2026))) == {1, 2}                # 14 of 17 seasons are needed; 13 are not enough
