"""The transfers added for players whom the main dataset lists without any."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from clean import add_missing_players  # noqa: E402

COLS = ["player_id", "transfer_date", "transfer_season", "from_club_id", "to_club_id", "from_club_name", "to_club_name",
        "transfer_fee", "market_value_in_eur", "player_name"]
MAIN = pd.DataFrame([(1, "2017-08-03", "17/18", 131, 583, "Barcelona", "PSG", 222e6, 100e6, "Known")], columns=COLS)
PLAYERS = pd.DataFrame({"player_id": [1, 2], "name": ["Known", "Added"]})


def _history(rows):
    return pd.DataFrame(rows, columns=["player_id", "season_name", "transfer_date", "from_team_id", "from_team_name", "to_team_id",
                                       "to_team_name", "transfer_type", "value_at_transfer", "transfer_fee"])


def test_only_missing_players_of_the_table_are_added_and_nothing_else_changes():
    h = _history([(1, "17/18", "2017-08-03", 131, "Barca", 583, "Paris SG", "Transfer", 1, 1),    # already in the main data
                  (2, "18/19", "2018-07-01", 583, "Paris SG", 7, "New club", "Transfer", 5, 10),
                  (3, "18/19", "2018-07-01", 583, "Paris SG", 7, "New club", "Transfer", 5, 10)])  # not in the player table
    out = add_missing_players(MAIN, h, PLAYERS)
    pd.testing.assert_frame_equal(out.iloc[:1], MAIN)
    assert len(out) == 2 and out.player_id.iloc[1] == 2 and out.player_name.iloc[1] == "Added"
    assert out.from_club_name.iloc[1] == "PSG" and out.to_club_name.iloc[1] == "New club"          # known clubs keep their name


def test_zero_is_unknown_and_unusable_or_repeated_rows_are_dropped():
    row = (2, "18/19", "2018-07-01", 583, "Paris SG", 7, "New club", "Transfer", 0, 0)
    out = add_missing_players(MAIN, _history([row, row, (2, "18/19", None, 7, "a", 8, "b", "Transfer", 0, 0),
                                              (2, None, "2019-07-01", 7, "a", 8, "b", "Transfer", 0, 0)]), PLAYERS)
    assert len(out) == 2 and out.transfer_fee.isna().iloc[1] and out.market_value_in_eur.isna().iloc[1]
