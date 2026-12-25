"""The exact "changes" null and its floor (src/steptest.py)."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from steptest import exact_p_changes, null_steps, pvalues, smallest_p  # noqa: E402

YEARS = range(2014, 2026)


def test_floor_for_twelve_seasons():
    assert smallest_p(12) == pytest.approx(1 / 495)


def test_no_series_goes_below_the_floor_and_the_largest_step_reaches_it():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = pd.Series(rng.normal(size=12), YEARS)
        y.loc[2020:] += 1e6
        assert exact_p_changes(y, 2020) >= smallest_p(12) - 1e-12
    d = np.array([1, 2, 3, 9, 100, 10, 4, 5, 6, 7, 8.0])        # d_t largest, its neighbours the next two
    y = pd.Series(np.r_[0, np.cumsum(d)], YEARS)
    assert exact_p_changes(y, 2019) == pytest.approx(1 / 495)


def test_exact_p_matches_the_simulated_one():
    y = pd.Series(np.random.default_rng(2).normal(size=12).cumsum(), YEARS)
    obs, null = null_steps(y.to_frame("m"), list(range(2016, 2025)), "changes", 20000)
    p = pvalues(obs, null)["m"]
    for t in (2016, 2019, 2024):
        assert exact_p_changes(y, t) == pytest.approx(p[t], abs=0.01)
