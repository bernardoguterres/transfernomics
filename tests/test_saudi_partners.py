"""Distinct partner clubs of a league (src/saudi_partners.py)."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from saudi_partners import partner_clubs  # noqa: E402


def test_partner_clubs_counts_outside_clubs_once_in_either_direction():
    league = {1, 2}
    d = pd.DataFrame([(10, 1), (10, 1), (10, 2), (1, 10), (2, 11), (1, 2), (12, 13)], columns=["src", "dst"])
    assert partner_clubs(d, league) == {10, 11}      # repeated, two-way and within-league moves add nothing
    assert partner_clubs(d, {12}) == {13}
