"""The exact permutation test, its floor and the corrections for many tests (src/steptest.py)."""
import pathlib
import sys
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from steptest import bh, calibrated, holm, null_steps, pvalues, smallest_p, step, weights  # noqa: E402

YEARS = range(2014, 2026)
DATES = list(range(2016, 2025))


def p_of(y, t, method):
    return pvalues(*null_steps(y.to_frame("m"), DATES, method)).loc[t, "m"]


def test_every_distinct_assignment_is_listed_once():
    for method, n in (("changes", 495), ("levels", 2970)):
        w = weights(12, method)
        assert len(w) == n == len(np.unique(w, axis=0))


def test_floor_for_twelve_seasons():
    assert smallest_p(12) == pytest.approx(1 / 495)


def test_no_series_goes_below_the_floor_and_the_largest_step_reaches_it():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = pd.Series(rng.normal(size=12), YEARS)
        y.loc[2020:] += 1e6
        assert p_of(y, 2020, "changes") >= smallest_p(12) - 1e-12
        assert p_of(y, 2020, "levels") >= 2 / 2970 - 1e-12       # swapping the two pairs gives the same size
    d = np.array([1, 2, 3, 9, 100, 10, 4, 5, 6, 7, 8.0])        # d_t largest, its neighbours the next two
    y = pd.Series(np.r_[0, np.cumsum(d)], YEARS)
    assert p_of(y, 2019, "changes") == pytest.approx(1 / 495)


@pytest.mark.parametrize("n", [6, 7])
def test_the_list_gives_the_same_p_as_all_orders(n):
    """On a short series every one of the n! orders can be tried."""
    y = pd.Series(np.random.default_rng(2).normal(size=n).cumsum(), range(n))
    X = np.c_[np.ones(n), np.arange(n)]
    r = y.to_numpy() - X @ np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
    for method, z in (("changes", np.diff(y)), ("levels", r)):
        full = []
        for q in permutations(z):
            v = np.r_[0, np.cumsum(q)] if method == "changes" else np.array(q)
            full.append(abs(v[2] + v[3] - v[0] - v[1]) / 2)
        obs = abs(step(y if method == "changes" else pd.Series(r), 2))
        got = pvalues(*null_steps(y.to_frame("m"), [2], method)).loc[2, "m"]
        assert got == pytest.approx(np.mean(np.array(full) >= obs - 1e-9))


def test_reported_p_is_the_larger_one_and_joint_p_of_one_metric_is_its_own_p():
    P = pd.DataFrame(np.random.default_rng(3).normal(size=(12, 2)).cumsum(axis=0), YEARS, ["a", "b"])
    c, l, p, j = calibrated(P, DATES, {"a": ["a"]})
    assert np.allclose(p, np.maximum(c, l)) and np.allclose(j["a"], p["a"])


def test_corrections_for_many_tests():
    p = [0.01, 0.04, 0.03, 0.5]
    assert np.allclose(holm(p), [0.04, 0.09, 0.09, 0.5])
    assert np.allclose(bh(p), [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert (holm(p) >= bh(p) - 1e-12).all()
