"""Repeated links and league mixing (src/partners.py)."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from partners import link_turnover, mixing_shift, mixing_shift_equal, repeated_links  # noqa: E402

T = lambda e: pd.DataFrame(e, columns=["src", "dst"])


def test_repeated_links_counts_distinct_directed_links():
    before, after = T([(1, 2), (1, 2), (2, 3), (4, 5)]), T([(1, 2), (3, 2), (4, 5), (4, 5), (6, 7)])
    r = repeated_links(before, after, n_null=5)
    assert r["links_after"] == 4 and r["repeated"] == pytest.approx(2 / 4)   # (3, 2) is not (2, 3)


def test_repeated_and_surviving_links_have_different_denominators():
    before, after = T([(1, 2), (2, 3)]), T([(1, 2), (3, 2), (4, 5), (6, 7), (7, 8)])    # the market grew
    r = link_turnover(before, after)
    assert (r["repeated"], r["survival"], r["dissolved"]) == (1 / 5, 1 / 2, 1 / 2)
    assert r["jaccard"] == pytest.approx(1 / 6)


def test_mixing_shift_is_the_share_of_links_that_change_league_pair():
    lg = {1: "A", 2: "A", 3: "B", 4: "B", 5: "C", 6: "C"}
    before, after = T([(1, 2), (3, 4), (1, 3), (5, 6)]), T([(2, 1), (4, 3), (1, 5), (1, 6)])
    r = mixing_shift(before, after, lg, n_shuffle=50)
    assert r["mix_shift"] == pytest.approx(0.5)                              # A->B and C->C became A->C
    same = mixing_shift(before, before, lg, n_shuffle=200)
    assert same["mix_shift"] == 0 and same["mix_excess"] <= 0 and same["mix_p"] == 1


def test_equal_n_shift_does_not_depend_on_how_many_links_were_recorded():
    lg = {i: "AB"[i % 2] for i in range(400)}
    rng = np.random.default_rng(0)
    draw = lambda n: T([tuple(rng.choice(400, 2, replace=False)) for _ in range(n)])   # one and the same mix
    small, large = [mixing_shift_equal(draw(n), draw(n), lg, 100, 100, n_draws=300) for n in (150, 3000)]
    assert abs(small) < 0.06 and abs(large) < 0.03
    A, B = [i for i in range(400) if i % 2 == 0], [i for i in range(400) if i % 2]
    inside = T([tuple(rng.choice(A, 2, replace=False)) for _ in range(300)])
    across = T([(rng.choice(A), rng.choice(B)) for _ in range(300)])
    assert mixing_shift_equal(inside, across, lg, 100, 100, n_draws=50) > 0.8
