"""Build directed transfer networks (seller -> buyer) from the cleaned transfers.

Two layers:
  paid      transfers with a fee > 0, edge weight = total fee (EUR)
  movement  all permanent moves (loans excluded by clean.py), edge weight = number of moves
"""
from __future__ import annotations

import pathlib
from typing import Iterable

import networkx as nx
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

SEASONS = list(range(2014, 2026))  # 14/15 ... 25/26 (season start year)
WINDOWS = {
    "neymar_pre": [2015, 2016],
    "neymar_post": [2017, 2018],
    "ronaldo_pre": [2021, 2022],
    "ronaldo_post": [2023, 2024],
    "persistence": [2025],
}
NEYMAR_DATE = pd.Timestamp("2017-08-03")
RONALDO_DATE = pd.Timestamp("2023-01-01")
PIF_DATE = pd.Timestamp("2023-06-05")


def season_label(y: int) -> str:
    return f"{y % 100:02d}/{(y + 1) % 100:02d}"


def load_clean(path: pathlib.Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path or PROCESSED / "transfers_clean.csv.gz", parse_dates=["date"])
    clubs = pd.read_csv(PROCESSED / "clubs.csv")
    return df, clubs


def club_names(df: pd.DataFrame) -> dict[int, str]:
    s = pd.concat([df[["src", "from_name"]].set_axis(["id", "name"], axis=1),
                   df[["dst", "to_name"]].set_axis(["id", "name"], axis=1)])
    return s.drop_duplicates("id").set_index("id")["name"].to_dict()


def balanced_panel(df: pd.DataFrame, min_seasons: int = 10) -> set[int]:
    """Clubs with at least one paid transfer in at least `min_seasons` of the 12 study seasons.

    Only SEASONS count: the cleaned file also holds a few earlier and later rows."""
    p = df[df.paid & df.season.isin(SEASONS)]
    active = pd.concat([p[["src", "season"]].set_axis(["c", "season"], axis=1),
                        p[["dst", "season"]].set_axis(["c", "season"], axis=1)]).drop_duplicates().groupby("c").size()
    return set(active[active >= min_seasons].index)


def build_graph(df: pd.DataFrame, seasons: Iterable[int] | None = None, layer: str = "paid",
                clubs: pd.DataFrame | None = None, names: dict | None = None) -> nx.DiGraph:
    """Directed weighted graph for the given seasons and layer."""
    d = df if seasons is None else df[df.season.isin(list(seasons))]
    if layer == "paid":
        d = d[d.paid]
    elif layer != "movement":
        raise ValueError(layer)
    agg = d.groupby(["src", "dst"]).agg(count=("player_id", "size"), fee=("fee", lambda s: s.fillna(0).sum()))
    G = nx.DiGraph()
    for (u, v), r in agg.iterrows():
        w = r["fee"] if layer == "paid" else r["count"]
        G.add_edge(int(u), int(v), weight=float(w), count=int(r["count"]), fee=float(r["fee"]))
    names = names or club_names(df)
    league = {} if clubs is None else clubs.set_index("club_id")["league"].to_dict()
    group = {} if clubs is None else clubs.set_index("club_id")["group"].to_dict()
    for n in G.nodes:
        G.nodes[n]["name"] = names.get(n, str(n))
        G.nodes[n]["league"] = league.get(n, "untracked")
        G.nodes[n]["group"] = group.get(n, "Untracked")
    return G


def season_graphs(df, layer="paid", clubs=None, seasons=SEASONS) -> dict[int, nx.DiGraph]:
    names = club_names(df)
    return {s: build_graph(df, [s], layer, clubs, names) for s in seasons}


def window_graphs(df, layer="paid", clubs=None) -> dict[str, nx.DiGraph]:
    names = club_names(df)
    return {k: build_graph(df, v, layer, clubs, names) for k, v in WINDOWS.items()}
