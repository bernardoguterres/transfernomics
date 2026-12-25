"""The shared metric panel (src/panel.py): windows, ranks and the rows it stores."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from panel import FILE, FILE_MOVEMENT, NULLED, load_panels, step_change, step_pct, step_rank  # noqa: E402
from steptest import step  # noqa: E402

Y = pd.Series([1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 4.0, 4.0], index=range(2014, 2022))


def test_step_change_compares_equal_windows_on_both_sides():
    assert step_change(Y, 2017) == 4 and step_change(Y, 2017, k=1) == 4
    assert step_change(Y, 2020, k=1) == -1
    assert step_change(Y, 2017) == step(Y, 2017)               # same definition as the calibrated test


def test_step_rank_uses_absolute_size_and_only_dates_with_full_windows():
    assert step_rank(Y, 2017) == (4, 1)
    assert step_rank(-Y, 2017) == (-4, 1)                      # a fall counts as much as a rise
    d, r = step_rank(Y, 2020)                                  # steps by date 2016..2020: 2, 4, 2, -0.5, -1
    assert d == -1 and r == 4


def test_step_pct_measures_the_excess_against_the_raw_level_and_fees_in_euros():
    p = pd.DataFrame({"m_raw": [2.0] * 8, "log_fees": np.log([1.0, 1, 1, 2, 2, 2, 2, 2]),
                      "total_fees_bn": [1.0, 1, 1, 2, 2, 2, 2, 2]}, index=range(2014, 2022))
    p["reciprocity_raw"], p["reciprocity_x"] = 4.0, [0.0, 0, 0, 1, 1, 1, 1, 1]
    assert step_pct(p, "reciprocity_x", 2017) == pytest.approx(0.25)   # one point of excess on a level of four
    assert step_pct(p, "log_fees", 2017) == pytest.approx(1.0)         # fees doubled


@pytest.mark.parametrize("file", [FILE, FILE_MOVEMENT])
def test_stored_z_scores_follow_from_the_stored_null_moments(file):
    P = load_panels(file)
    assert set(P) == {"baseline", "tracked", "balanced", "no_saudi", "balanced_saudi"}
    for p in P.values():
        assert list(p.index) == list(range(2014, 2026))
        for m in NULLED:
            assert np.allclose(p[f"{m}_x"], p[f"{m}_raw"] - p[f"{m}_null_mean"])
            q = p[p[f"{m}_null_sd"] > 0]           # z is undefined where all random networks agree
            assert p[f"{m}_z"].notna().equals(p[f"{m}_null_sd"] > 0)
            assert np.allclose(q[f"{m}_z"] * q[f"{m}_null_sd"], q[f"{m}_x"])   # the excess is z without its scale


def test_restricted_networks_are_subsets_of_the_full_one():
    P = load_panels()
    for k in ("tracked", "balanced", "balanced_saudi", "no_saudi"):
        assert (P[k].links <= P["baseline"].links).all() and (P[k].clubs <= P["baseline"].clubs).all()
