"""Did the clubs a shock reached change their own neighbourhood in the network? (notebook 18)

The step test compares twelve seasons; this test compares hundreds of clubs at one date. For every club active
in the two seasons before and the two from a date, `club_changes` measures how its own links changed, and
`exposure_effect` compares the clubs that the money reached with all other clubs at the same date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUTCOMES = ["kept", "clustering", "two_way", "partners"]


def neighbourhoods(d: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Partners, partners traded with in both directions, and local clustering of every club in a transfer table."""
    links = set(zip(d.src, d.dst))
    partners, both = {}, {}
    for u, v in links:
        partners.setdefault(u, set()).add(v)
        partners.setdefault(v, set()).add(u)
        if (v, u) in links:
            both.setdefault(u, set()).add(v)
    clustering = {u: sum(len(partners[x] & s) for x in s) / (len(s) * (len(s) - 1))
                  for u, s in partners.items() if len(s) > 1}
    return partners, both, clustering


def club_changes(df: pd.DataFrame, league: dict, date: int, drop=frozenset(), min_partners: int = 2) -> pd.DataFrame:
    """One row per club with at least `min_partners` partners in both windows, on all permanent moves.
    Clubs in `drop`, and every link with them, are left out before anything is measured.

    kept        share of the club's partners after the date that it already had before it
    clustering  change in the share of its pairs of partners that trade with each other
    two_way     change in the share of its partners it both buys from and sells to
    partners    log change in its number of partners
    """
    d = df[~df.src.isin(drop) & ~df.dst.isin(drop)]
    before, after = d[d.season.isin([date - 2, date - 1])], d[d.season.isin([date, date + 1])]
    (pa, ba, ca), (pb, bb, cb) = neighbourhoods(before), neighbourhoods(after)
    fees = before[before.paid]
    earned, spent = fees.groupby("src").fee.sum().to_dict(), fees.groupby("dst").fee.sum().to_dict()
    rows = []
    for c in sorted(pa.keys() & pb.keys()):
        a, b = pa[c], pb[c]
        if min(len(a), len(b)) < max(min_partners, 2):
            continue
        rows.append({"club": c, "kept": len(a & b) / len(b), "clustering": cb[c] - ca[c],
                     "two_way": len(bb.get(c, ())) / len(b) - len(ba.get(c, ())) / len(a),
                     "partners": np.log(len(b) / len(a)), "log_before": np.log(len(a)), "log_after": np.log(len(b)),
                     "log_earned": np.log1p(earned.get(c, 0) / 1e6), "log_spent": np.log1p(spent.get(c, 0) / 1e6),
                     "league": league.get(c, "untracked")})
    return pd.DataFrame(rows)


def exposure_effect(clubs: pd.DataFrame, exposed: set, after: bool = True) -> pd.DataFrame:
    """Difference between exposed and other clubs in each outcome, holding fixed the club's league, its number of
    partners, and its fees earned and spent before the date. 95% intervals from standard errors clustered by league
    or robust to heteroscedasticity, whichever are larger. The number of partners after the date is held fixed too for
    every outcome but `partners`, as a club with more partners keeps a smaller share of them; the money could itself
    change that number, so `after=False` uses only what was known before the date."""
    e = clubs.assign(x=clubs.club.isin(exposed).astype(int))
    rows = []
    for y in OUTCOMES:
        size = "log_before" if y == "partners" or not after else "log_before + log_after"
        m = smf.ols(f"{y} ~ x + {size} + log_earned + log_spent + C(league)", e)
        clustered = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.league)[0]})
        robust = m.fit(cov_type="HC1")
        fit = max((clustered, robust), key=lambda f: f.bse["x"])
        lo, hi = fit.conf_int().loc["x"]
        rows.append({"outcome": y, "effect": fit.params["x"], "ci_low": lo, "ci_high": hi, "n_exposed": int(e.x.sum()),
                     "n_clubs": len(e), "mean_other": e.loc[e.x == 0, y].mean(), "mean_exposed": e.loc[e.x == 1, y].mean()})
    return pd.DataFrame(rows).set_index("outcome")


def lead_change(by_date: dict, exposed: set, event: int, outcome: str = "kept") -> pd.Series:
    """How the exposed clubs' lead over similar clubs at `event` differs from their lead at the other dates.
    `by_date` maps each date to its `club_changes`. Controls and leagues have their own effect at every date;
    intervals are clustered by club, as the same clubs return at several dates."""
    p = pd.concat([c.assign(date=t) for t, c in by_date.items()], ignore_index=True)
    p["x"] = p.club.isin(exposed).astype(int)
    p["x_event"] = p.x * (p.date == event)
    fit = smf.ols(f"{outcome} ~ x + x_event + (log_before + log_after + log_earned + log_spent) * C(date) + C(league):C(date)",
                  p).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p.club)[0]})
    lo, hi = fit.conf_int().loc["x_event"]
    return pd.Series({"earlier_lead": fit.params["x"], "change": fit.params["x_event"], "ci_low": lo, "ci_high": hi})


def sellers_to(df: pd.DataFrame, buyers, date: int) -> set:
    """Clubs outside `buyers` that sold a player to one of them for a fee in the two seasons from `date`."""
    d = df[df.paid & df.season.isin([date, date + 1])]
    return set(d[d.dst.isin(buyers) & ~d.src.isin(buyers)].src)
