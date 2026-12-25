"""Club-level exposure test (src/exposure.py)."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from exposure import club_changes, exposure_effect, lead_change, neighbourhoods, sellers_to


def _t(rows):
    return pd.DataFrame(rows, columns=["src", "dst", "season", "fee"]).assign(paid=lambda d: d.fee > 0)


def test_neighbourhoods_on_a_triangle_with_a_tail():
    p, both, cl = neighbourhoods(_t([(1, 2, 0, 1), (2, 3, 0, 1), (3, 1, 0, 1), (1, 3, 0, 1), (3, 4, 0, 1)]))
    assert p[3] == {1, 2, 4} and both == {1: {3}, 3: {1}}
    assert cl[1] == 1 and cl[3] == 1 / 3 and 4 not in cl


def test_club_changes_and_dropped_clubs():
    d = _t([(1, 2, 2015, 5e6), (1, 3, 2016, 0), (1, 2, 2017, 0), (2, 1, 2018, 0), (1, 4, 2018, 0), (1, 9, 2018, 9e6)])
    r = club_changes(d, {}, 2017, drop={9}).set_index("club").loc[1]
    assert r.kept == 1 / 2 and r.two_way == 1 / 2 and r.partners == 0      # partners {2, 3} -> {2, 4}; 9 is ignored
    assert np.isclose(r.log_earned, np.log1p(5))
    assert sellers_to(d, {9}, 2017) == {1}


def test_effect_recovers_a_planted_loss_of_partners():
    rng = np.random.default_rng(0)
    n = 1200
    c = pd.DataFrame({"club": range(n), "league": rng.choice(list("abcdefghij"), n), "log_before": rng.normal(2, .5, n),
                      "log_after": rng.normal(2, .5, n), "log_earned": rng.normal(1, 1, n), "log_spent": rng.normal(1, 1, n)})
    for y in ("clustering", "two_way", "partners"):
        c[y] = rng.normal(0, .05, n)
    exposed = set(range(100))
    c["kept"] = .15 + .02 * c.log_earned + rng.normal(0, .08, n) - .05 * c.club.isin(exposed)
    e = exposure_effect(c, exposed)
    assert e.loc["kept", "ci_low"] < -.05 < e.loc["kept", "ci_high"] < 0
    assert e.loc["kept", "n_exposed"] == 100 and e.loc["kept", "n_clubs"] == n


def test_lead_change_separates_a_standing_lead_from_a_new_fall():
    """Exposed clubs always lead by 3 points and lose 4 at the event: unbiased, and 95% intervals cover the truth."""
    exposed, n, runs = set(range(150)), 1000, []
    for seed in range(40):
        rng, by_date = np.random.default_rng(seed), {}
        for date in (2017, 2019, 2021, 2023):
            c = pd.DataFrame({k: rng.normal(2, .5, n) for k in ("log_before", "log_after", "log_earned", "log_spent")})
            c = c.assign(club=range(n), league=np.array(list("abcde"))[np.arange(n) % 5])
            x = c.club.isin(exposed)
            by_date[date] = c.assign(kept=.12 + .03 * x - .04 * x * (date == 2023) + rng.normal(0, .05, n))
        runs.append(lead_change(by_date, exposed, 2023))
    r = pd.DataFrame(runs)
    assert abs(r.earlier_lead.mean() - .03) < .002 and abs(r.change.mean() + .04) < .003
    assert ((r.ci_low < -.04) & (r.ci_high > -.04)).mean() >= .85
