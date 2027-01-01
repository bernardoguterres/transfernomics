"""What Saudi clubs paid for players of other leagues, relative to market value, against other buyers.

Purchases from tracked clubs of another league, for a known fee and market value, in 2023/24-2025/26 and in the two
seasons before. Deals between Saudi clubs are shown apart, because their fees are far above market value.
Intervals: 2.5th-97.5th percentiles of the median over 5,000 resamples of the buying clubs, so that a few busy
buyers do not make it look too certain. The last row compares similar players: a regression of the log ratio on a Saudi
buyer, with the player's age, age squared, position and log market value, the seller's league and the season held fixed,
and standard errors clustered by buyer (the ratio is exp(coefficient)).

    python src/saudi_prices.py   -> tables/saudi_prices.csv   (a few seconds)
"""
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from clean import load_raw
from networks import load_clean

ROOT = pathlib.Path(__file__).resolve().parents[1]
N_BOOT = 5000


def purchases() -> pd.DataFrame:
    """Paid purchases with a market value: seller's league, buyer's league and fee over value."""
    moves, clubs = load_clean()
    league = clubs.set_index("club_id").league
    p = moves[moves.paid & (moves.mv > 0) & (moves.fee > 0)].copy()
    p["sold_by"], p["bought_by"] = p.src.map(league), p.dst.map(league)
    p["ratio"] = p.fee / p.mv
    return p


def summary(p: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Median fee over market value, with an interval that resamples buying clubs."""
    groups = [g.to_numpy() for _, g in p.groupby("dst").ratio]
    boot = [np.median(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
            for _ in range(N_BOOT)]
    return {"purchases": len(p), "buyers": len(groups), "median_ratio": p.ratio.median(),
            "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5), "fees_m": p.fee.sum() / 1e6}


def similar_players(p: pd.DataFrame) -> dict:
    """How much more Saudi clubs paid than other buyers for similar players of other leagues."""
    who = load_raw()["players"][["player_id", "date_of_birth", "position"]]
    q = p.merge(who, on="player_id", how="left")
    q["age"] = (q.date - pd.to_datetime(q.date_of_birth)).dt.days / 365.25
    q = q.dropna(subset=["age", "position"]).assign(saudi=lambda d: d.bought_by.eq("SA1").astype(int),
                                                    y=lambda d: np.log(d.ratio), lv=lambda d: np.log(d.mv))
    fit = smf.ols("y ~ saudi + age + I(age**2) + C(position) + lv + C(sold_by) + C(season)", data=q).fit(
        cov_type="cluster", cov_kwds={"groups": q.dst})
    lo, hi = np.exp(fit.conf_int().loc["saudi"])
    return {"purchases": int(q.saudi.sum()), "buyers": q[q.saudi == 1].dst.nunique(),
            "median_ratio": np.exp(fit.params["saudi"]), "lo": lo, "hi": hi, "fees_m": q[q.saudi == 1].fee.sum() / 1e6}


if __name__ == "__main__":
    p, rng, rows = purchases(), np.random.default_rng(1), []
    saudi = p.bought_by.eq("SA1")
    abroad = p.sold_by.notna() & p.sold_by.ne("SA1") & p.sold_by.ne(p.bought_by)
    for period, seasons in (("2023/24-2025/26", (2023, 2025)), ("2021/22-2022/23", (2021, 2022))):
        now = p.season.between(*seasons)
        for name, mask in (("Saudi clubs, from other leagues", saudi & abroad),
                           ("Other clubs, from other leagues", ~saudi & abroad),
                           ("Other tracked clubs, from other leagues", ~saudi & abroad & p.bought_by.notna()),
                           ("Saudi clubs, from Saudi clubs", saudi & p.sold_by.eq("SA1"))):
            rows.append({"period": period, "purchases_by": name, **summary(p[now & mask], rng)})
        rows.append({"period": period, "purchases_by": "Saudi clubs against others, similar players",
                     **similar_players(p[now & abroad])})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "tables" / "saudi_prices.csv", index=False, float_format="%.4f")
    print(out.round(2).to_string())
