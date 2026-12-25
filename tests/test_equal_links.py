"""The equal-links check (src/equal_links.py) and the rate of the robustness rule (src/rule_rate.py)."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from equal_links import thin  # noqa: E402
from panel import load_panels, step_pct, step_rank  # noqa: E402
from rule_rate import DATES, METRICS, rule, shuffled, values  # noqa: E402

TAB = pathlib.Path(__file__).resolve().parents[1] / "tables"


def test_thinning_keeps_the_asked_number_of_existing_links():
    edges = [(i, j) for i in range(9) for j in range(9) if i != j]
    g = thin(edges, 20, np.random.default_rng(0))
    assert g.number_of_edges() == 20 and set(g.edges) <= set(edges)


def test_equal_links_holds_the_size_fixed_within_a_network():
    p = pd.read_csv(TAB / "equal_links_seasons.csv")
    assert (p.groupby("network").links.nunique() == 1).all()
    links = load_panels()                                       # ... at the size of the study's smallest season
    assert all(p[p.network == n].links.iloc[0] == links[n].links.min() for n in p.network.unique())


def test_the_vectorised_rule_equals_the_notebooks():
    P = load_panels()
    passes = rule(values(P))
    slow = lambda m, t: abs(step_pct(P["baseline"], m, t)) >= 0.05 and all(
        step_rank(P[k][m], t)[1] <= 2 for k in ("baseline", "tracked", "balanced"))
    assert all(passes[i, j] == slow(m, t) for i, t in enumerate(DATES) for j, m in enumerate(METRICS))
    n = pd.read_csv(TAB / "significance_all_dates.csv").set_index(["metric", "date"]).passes   # the metrics that moved
    assert all(passes[DATES.index(t), METRICS.index(m)] == v for (m, t), v in n.items())


def test_random_orders_keep_the_values_they_shuffle():
    A = values(load_panels())
    Y = shuffled(A, "changes", 3, np.random.default_rng(0))
    assert Y.shape == (3, *A.shape) and np.allclose(Y[:, :, 0], A[:, 0]) and np.allclose(Y[:, :, -1], A[:, -1])
    X = shuffled(A, "levels", 2, np.random.default_rng(0))
    assert np.allclose(X.mean(axis=2), A.mean(axis=1))
