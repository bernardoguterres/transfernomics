"""Exact permutation test for a step change at a given date in a short annual series.

The step at date t is  Delta(t) = (y_t + y_{t+1})/2 - (y_{t-2} + y_{t-1})/2.

Two null models, both reordering seasons with ONE order shared by all metrics (so the correlation between metrics is kept
and joint statistics are valid):

* "changes": the season-to-season changes d_s = y_s - y_{s-1} are exchangeable (a random walk with a steady drift; an
  accelerating trend is not covered). Delta(t) = (d_{t-1} + 2 d_t + d_{t+1}) / 2 uses three of the n - 1 changes and its
  two outer ones interchangeably, so (n - 1) x C(n - 2, 2) assignments are distinct: 495 for twelve seasons.
* "levels": the deviations from a linear trend are exchangeable (a stationary series around a trend). Delta(t) uses two
  pairs of the n seasons: C(n, 2) x C(n - 2, 2) assignments, 2,970 for twelve seasons. Swapping the pairs only changes the
  sign, so a two-sided p is at least 2/2,970. The deviations come from a fitted trend, so they are exchangeable only
  approximately: the list of assignments is complete, but this test is not exact in the strict sense.

Every distinct assignment is listed, so the p-values carry no simulation error: they are shares of the 495 or 2,970
equally likely assignments, the observed one included. Under either null every date has the same distribution.

Exchangeable means that every order of what is shuffled was equally likely. Runs of similar seasons (COVID) break this.

A p-value valid under either null is the larger of the two; we report that one.
"""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


def step(y, t):
    """Delta(t) for a Series y indexed by season."""
    return y.loc[[t, t + 1]].mean() - y.loc[[t - 2, t - 1]].mean()


def weights(n, method):
    """One row per distinct assignment: the weight of each change ("changes") or season ("levels") in the step."""
    rows = []
    if method == "changes":
        for i in range(n - 1):
            for j, k in combinations([x for x in range(n - 1) if x != i], 2):
                w = np.zeros(n - 1)
                w[i], w[[j, k]] = 1, 0.5
                rows.append(w)
    elif method == "levels":
        for a in combinations(range(n), 2):
            for b in combinations([x for x in range(n) if x not in a], 2):
                w = np.zeros(n)
                w[list(a)], w[list(b)] = -0.5, 0.5
                rows.append(w)
    else:
        raise ValueError(method)
    return np.array(rows)


def null_steps(panel, dates, method="changes"):
    """Observed steps (DataFrame dates x metrics) and the steps of every distinct assignment (assignments x metrics).

    panel: DataFrame (consecutive seasons x metrics), no missing values."""
    seasons, Y = list(panel.index), panel.to_numpy(float)
    X = np.c_[np.ones(len(Y)), np.arange(len(Y))]
    # the trend adds the same constant to every step, so under "levels" the deviation is tested
    Z = Y if method == "changes" else Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    pos = [seasons.index(t) for t in dates]
    obs = np.stack([(Z[i] + Z[i + 1] - Z[i - 2] - Z[i - 1]) / 2 for i in pos])
    return pd.DataFrame(obs, index=dates, columns=panel.columns), weights(len(Y), method) @ (np.diff(Y, axis=0) if method == "changes" else Z)


def pvalues(obs, null):
    """Two-sided p-values: the share of the assignments with |Delta*| >= |Delta|."""
    o = np.abs(obs.to_numpy())[:, None, :]
    return pd.DataFrame((np.abs(null)[None] >= o - 1e-12 - 1e-9 * o).mean(axis=1), index=obs.index, columns=obs.columns)


def joint_pvalues(obs, null, metrics=None):
    """Does a date move a set of metrics, taken together, more than a random date?

    S(t) = sum over metrics of |Delta_m(t)| / sd_m, with sd_m the null standard deviation of the metric's
    step; the null of S uses the same assignments for all metrics, so correlated metrics are not double counted."""
    metrics = list(obs.columns) if metrics is None else list(metrics)
    nl = null[:, [list(obs.columns).index(m) for m in metrics]]
    sd = nl.std(axis=0)
    s_null = (np.abs(nl) / sd).sum(axis=1)
    return pd.Series([(s_null >= s - 1e-9).mean() for s in (np.abs(obs[metrics].to_numpy()) / sd).sum(axis=1)], index=obs.index)


def calibrated(panel, dates, metrics_sets=None):
    """p-values under both nulls and their maximum, per date and metric; and joint p-values (maximum
    of the two nulls) for each named set of metrics. Returns (p_changes, p_levels, p, joint)."""
    out, joint = {}, {}
    for method in ("changes", "levels"):
        obs, nul = null_steps(panel, dates, method)
        out[method] = pvalues(obs, nul)
        for name, ms in (metrics_sets or {}).items():
            joint.setdefault(name, []).append(joint_pvalues(obs, nul, ms))
    p = np.maximum(out["changes"], out["levels"])
    joint = pd.DataFrame({k: np.maximum(*v) for k, v in joint.items()})
    return out["changes"], out["levels"], p, joint


def smallest_p(n_seasons):
    """The smallest p-value the "changes" null allows, and so a floor for the larger of the two. The step uses
    three of the n - 1 changes, d_t once doubled and its two neighbours interchangeably, which leaves
    (n - 1) x C(n - 2, 2) equally likely assignments: 1/495 for twelve seasons ("levels" allows 2/2,970 = 1/1,485)."""
    return 1 / ((n_seasons - 1) * comb(n_seasons - 2, 2))


def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values) for a 1-D array."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def holm(p):
    """Holm adjusted p-values: control the chance of any false positive under every kind of dependence between tests."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))), 1)
    return out
