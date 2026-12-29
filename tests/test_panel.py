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


def test_step_pct_measures_the_excess_against_the_raw_level_and_fees_from_the_log_step():
    p = pd.DataFrame({"m_raw": [2.0] * 8, "log_fees": np.log([1.0, 1, 1, 2, 2, 2, 2, 2]),
                      "total_fees_bn": [1.0, 1, 1, 2, 2, 2, 2, 2]}, index=range(2014, 2022))
    p["reciprocity_raw"], p["reciprocity_x"] = 4.0, [0.0, 0, 0, 1, 1, 1, 1, 1]
    assert step_pct(p, "reciprocity_x", 2017) == pytest.approx(0.25)   # one point of excess on a level of four
    assert step_pct(p, "log_fees", 2017) == pytest.approx(1.0)         # fees doubled
    p["log_fees"] = np.log([1.0, 4, 4, 4, 4, 4, 4, 4])                 # geometric mean before: 2, after: 4
    assert step_pct(p, "log_fees", 2016) == pytest.approx(1.0)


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


# --- the premium is the log of a ratio: its level can be zero or negative (v3.7) ---------------------------------
def _premium(values):
    return pd.DataFrame({"median_log_premium": values}, index=range(2014, 2014 + len(values)), dtype=float)


def test_premium_change_is_the_change_in_fee_over_value():
    p = _premium(np.log([0.8, 0.8, 1.0, 1.0]))                       # fee / value rises from 0.8 to 1.0: +25%
    assert step_pct(p, "median_log_premium", 2016) == pytest.approx(0.25)


def test_premium_change_is_finite_when_the_level_before_is_zero():
    p = _premium([0.0, 0.0, 0.01, 0.01])                             # a 1% change is not an infinite one
    assert step_pct(p, "median_log_premium", 2016) == pytest.approx(np.expm1(0.01))
    assert step_pct(_premium([0.0] * 4), "median_log_premium", 2016) == 0


def test_premium_change_does_not_depend_on_the_unit_of_value():
    a, b = _premium([-0.1, 0.0, 0.05, 0.1]), _premium([0.9, 1.0, 1.05, 1.1])   # every ratio multiplied by e
    assert step_pct(a, "median_log_premium", 2016) == pytest.approx(step_pct(b, "median_log_premium", 2016))


def test_rule_rate_and_step_pct_agree_at_every_date():
    """The rule used on random orders is the rule used on the data, for every metric and without dividing by zero."""
    import rule_rate as rr
    P = load_panels()
    with np.errstate(all="raise"):
        got = rr.rule(rr.values(P))
    for i, t in enumerate(rr.DATES):
        for j, m in enumerate(rr.METRICS):
            want = abs(step_pct(P["baseline"], m, t)) >= 0.05 and all(step_rank(P[n][m], t)[1] <= 2 for n in rr.NETS)
            assert got[i, j] == want, (t, m)
