"""How many clubs outside its own league does a league trade with, before and after each date?

The report says that Saudi clubs gained trading partners. The partner counts of notebook 03 (`league_ranks.csv`) treat every
tracked league as one node, so they do not count clubs. Here every club outside the league counts once if it sold a player
to, or bought one from, any club of the league in the two seasons before a date or the two from it (the windows of the step
test). Every league is counted in the same way, with the same clubs in all seasons.

    python src/saudi_partners.py   -> tables/partner_clubs.csv          (every league, date and layer)
                                      tables/partner_clubs_saudi.csv    (Saudi clubs at 2023/24: checks of coverage;
                                                                         and the count for every pair of seasons)
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from networks import ROOT, SEASONS, balanced_panel, club_names, load_clean  # noqa: E402

DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]
RELEGATED = ["Abha", "Al-Tai", "Al-Batin", "Al-Adalah", "Ohod Club"]  # not in the dataset's Saudi list (notebook 03)


def partner_clubs(d: pd.DataFrame, league: set) -> set:
    """Distinct clubs outside `league` that traded a player with one of its clubs, in either direction."""
    sellers = set(d[d.dst.isin(league) & ~d.src.isin(league)].src)
    buyers = set(d[d.src.isin(league) & ~d.dst.isin(league)].dst)
    return sellers | buyers


if __name__ == "__main__":
    df, clubs = load_clean()
    df = df[df.season.isin(SEASONS)]
    leagues = clubs.groupby("league").club_id.apply(set).to_dict()
    saudi, fixed = set(clubs[clubs.group == "Saudi"].club_id), balanced_panel(df)
    relegated = {c for c, n in club_names(df).items() if n in RELEGATED} - saudi
    layers = {"paid": df[df.paid], "movement": df}

    rows = []
    for layer, d in layers.items():
        two = {s: d[d.season.isin([s, s + 1])] for s in SEASONS[:-1]}
        for name, members in leagues.items():
            count = {s: len(partner_clubs(x, members)) for s, x in two.items()}
            rows += [{"layer": layer, "date": t, "league": name, "before": count[t - 2], "after": count[t]} for t in DATES]
    out = pd.DataFrame(rows)
    out["ratio"] = out.after / out.before
    by = out.groupby(["layer", "date"])
    out["rank_ratio"] = by.ratio.rank(ascending=False, method="min").astype(int)
    out["rank_after"] = by.after.rank(ascending=False, method="min").astype(int)
    out.round(6).to_csv(ROOT / "tables" / "partner_clubs.csv", index=False)

    rows = []
    for layer, d in layers.items():
        two = {s: d[d.season.isin([s, s + 1])] for s in SEASONS[:-1]}
        active = lambda x: len(saudi & (set(x.src) | set(x.dst)))
        for s, x in two.items():
            p = partner_clubs(x, saudi)
            rows.append({"layer": layer, "first_season": s, "partners": len(p), "partners_fixed_panel": len(p & fixed),
                         "partners_with_relegated": len(partner_clubs(x, saudi | relegated)), "saudi_clubs_active": active(x)})
    chk = pd.DataFrame(rows)
    chk.to_csv(ROOT / "tables" / "partner_clubs_saudi.csv", index=False)
    print(out[(out.league == "SA1")].to_string(), chk.to_string(), sep="\n")
    print(out[(out.date == 2023)].sort_values("ratio", ascending=False).groupby("layer").head(4).to_string())
