"""Follow-the-money cascades through the paid transfer network.

A cascade starts from one sale: the selling club receives fee F on date t0. A club holding a
packet of money m received on date t "spends" it on its own purchases made in
(t - lead_days, t + window_days]. The packet is split across those purchases in proportion
to their fees (at most the remaining unfunded part of each purchase, so a purchase is never
funded twice within one cascade). The selling club of each purchase receives the attributed
amount on the purchase date, and the process repeats breadth-first until packets fall below
`min_amount` or `max_hops` is reached. No purchase later than `horizon_days` after the
original sale is used. Comparisons exclude seeds from seasons without full follow-up.

This is an accounting device, not a claim about clubs' actual budgets: it measures how far,
and how fast, a fee *could* have propagated through subsequent purchases.
"""
from __future__ import annotations

from collections import deque

import pandas as pd


def benchmark_sales(paid: pd.DataFrame, observed_through: pd.Timestamp,
                    horizon_days: int = 730) -> pd.DataFrame:
    """Select ten major sales per complete season with a fully observable horizon."""
    season_end = pd.to_datetime((paid.season + 1).astype(str) + "-06-30")
    horizon = pd.Timedelta(days=horizon_days)
    complete = ((season_end + horizon <= observed_through)
                & (paid.date + horizon <= observed_through))
    return (paid.loc[paid.season.ge(2014) & complete]
            .sort_values("fee", ascending=False, kind="stable").groupby("season").head(10))


def trace(paid: pd.DataFrame, seller: int, buyer: int, fee: float, date: pd.Timestamp,
          window_days: int = 365, lead_days: int = 0, min_amount: float = 1e6,
          max_hops: int = 6, horizon_days: int = 730, seed_index=None) -> pd.DataFrame:
    """Return one row per attributed flow: hop, payer, receiver, amount, date, player."""
    purchases = {c: g.sort_values("date") for c, g in paid.groupby("dst")}
    capacity = paid["fee"].to_dict()  # remaining unfunded fee per purchase (index -> EUR)
    if seed_index is not None:
        capacity[seed_index] = 0.0
    flows = [{"hop": 0, "payer": buyer, "receiver": seller, "amount": fee, "date": date,
              "player": None, "idx": seed_index}]
    queue = deque([(seller, fee, date, 1)])
    while queue:
        club, money, t, hop = queue.popleft()
        if hop > max_hops or money < min_amount or club not in purchases:
            continue
        p = purchases[club]
        lo = t - pd.Timedelta(days=lead_days)
        hi = min(t + pd.Timedelta(days=window_days), date + pd.Timedelta(days=horizon_days))
        cand = p[(p.date > lo) & (p.date <= hi)]
        cap = cand.index.map(lambda i: capacity[i]).to_series(index=cand.index)
        cap = cap[cap > 0]
        if cap.empty:
            continue
        spend = min(money, cap.sum())
        for i, c in cap.items():
            a = spend * c / cap.sum()
            capacity[i] -= a
            r = paid.loc[i]
            flows.append({"hop": hop, "payer": club, "receiver": int(r.src), "amount": a,
                          "date": r.date, "player": r.player_name, "idx": i})
            queue.append((int(r.src), a, r.date, hop + 1))
    return pd.DataFrame(flows)


def summarise(flows: pd.DataFrame, league: dict | None = None) -> dict:
    """Size of a cascade, excluding the seed transfer itself (hop 0)."""
    f = flows[flows.hop > 0]
    seed = flows.loc[flows.hop == 0, "amount"].iloc[0]
    receivers = set(f.receiver)
    out = {
        "seed_fee": seed,
        "recirculated": f.amount.sum(),
        "multiplier": f.amount.sum() / seed,
        "clubs_reached": len(receivers),
        "depth": int(f.hop.max()) if len(f) else 0,
        "transfers_funded": int(f.idx.nunique()),
    }
    if league is not None:
        out["leagues_reached"] = len({league.get(c, "untracked") for c in receivers})
    return out
