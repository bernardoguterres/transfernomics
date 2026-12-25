"""Time-respecting paths on dated transfer events (temporal network, Holme & Saramaki 2012).

A temporal path i -> j is a chain of events (u1, v1, t1), (u2, v2, t2), ... with v_k = u_{k+1} and
strictly increasing dates t1 < t2 < ...: a club can pass something on only after it has received it.

`hop_arrival` computes, for every source and every number of hops h, the earliest date at which the
source can reach each node with at most h hops (a Bellman-Ford iteration on events). From it follow
  * temporal reachability: share of ordered pairs (i, j) joined by a time-respecting path,
  * temporal efficiency (lecture 15): mean of 1 / d_ij over ordered pairs, where d_ij is the smallest
    number of hops of a time-respecting path (0 if none).
The static counterparts use the same events with time ignored (ordinary directed paths).
"""
from __future__ import annotations

import numpy as np

INF = np.iinfo(np.int64).max


def hop_distances(src: np.ndarray, dst: np.ndarray, t: np.ndarray | None, n: int, max_hops: int = 50) -> np.ndarray:
    """Matrix D[s, v] of the fewest hops of a time-respecting (or, with t=None, static) path s -> v.

    `src`, `dst` are node indices in 0..n-1 and `t` integer dates. Unreachable pairs get 0; D[s, s] = 0.
    """
    D = np.zeros((n, n), dtype=np.int32)
    if len(src) == 0:
        return D
    static = t is None
    t = np.zeros(len(src), dtype=np.int64) if static else np.asarray(t, dtype=np.int64)
    order = np.argsort(dst, kind="stable")
    src, dst, t = src[order], dst[order], t[order]
    starts = np.flatnonzero(np.r_[True, dst[1:] != dst[:-1]])
    heads = dst[starts]
    # A[s, v]: earliest arrival at v from s within h hops; the source "holds" it before any event
    A = np.full((n, n), INF, dtype=np.int64)
    np.fill_diagonal(A, -1)
    for h in range(1, max_hops + 1):
        au = A[:, src]                                   # arrival at each event's seller
        ok = au < t if not static else au < INF          # time-respecting: strictly earlier
        cand = np.where(ok, t, INF)
        best = np.minimum.reduceat(cand, starts, axis=1)  # earliest event into each head node
        new = A.copy()
        new[:, heads] = np.minimum(A[:, heads], best)
        newly = (new < INF) & (A == INF)
        if not newly.any():
            break
        D[newly] = h
        A = new
    return D


def pair_summary(D: np.ndarray, rows: np.ndarray | None = None) -> dict:
    """Reachability and efficiency over ordered pairs (i != j) with i, j in `rows` (default all)."""
    if rows is not None:
        D = D[np.ix_(rows, rows)]
    m = len(D)
    pairs = m * (m - 1)
    if pairs == 0:
        return {"reach": np.nan, "efficiency": np.nan}
    reached = D > 0
    inv = np.where(reached, 1.0 / np.maximum(D, 1), 0.0)
    return {"reach": reached.sum() / pairs, "efficiency": inv.sum() / pairs}
