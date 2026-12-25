"""Calibrated permutation test for a step change at a given date in a short annual series.

The step at date t is  Delta(t) = (y_t + y_{t+1})/2 - (y_{t-2} + y_{t-1})/2.

Two null models, both shuffling seasons with ONE permutation shared by all metrics (so the
correlation between metrics is kept and joint statistics are valid):

* "changes": the season-to-season changes d_s = y_s - y_{s-1} are exchangeable (a random walk with
  a steady drift; an accelerating trend is not covered). Since Delta(t) = (d_{t-1} + 2 d_t +
  d_{t+1}) / 2, a change made in a single season gets p of about 1/(2 x number of changes) at best.
* "levels": the deviations from a linear trend are exchangeable (a stationary series around a trend).

A p-value valid under either null is the larger of the two; we report that one.
"""
from itertools import permutations
from math import comb

import numpy as np
import pandas as pd


def step(y, t):
    """Delta(t) for a Series y indexed by season."""
    return y.loc[[t, t + 1]].mean() - y.loc[[t - 2, t - 1]].mean()


def _steps(Y, pos):
    """Delta at season positions pos from a (..., n_seasons, M) array of levels."""
    return np.stack([(Y[..., i, :] + Y[..., i + 1, :] - Y[..., i - 2, :] - Y[..., i - 1, :]) / 2 for i in pos], axis=-2)


def null_steps(panel, dates, method="changes", n_perm=20000, seed=0):
    """Observed steps (DataFrame dates x metrics) and the null array (n_perm x len(dates) x M).

    panel: DataFrame (consecutive seasons x metrics), no missing values."""
    seasons = list(panel.index)
    pos = [seasons.index(t) for t in dates]
    Y = panel.to_numpy(float)
    n = len(Y)
    rng = np.random.default_rng(seed)
    if method == "changes":
        D = np.diff(Y, axis=0)
        idx = np.array([rng.permutation(n - 1) for _ in range(n_perm)])
        Ys = np.concatenate([np.broadcast_to(Y[0], (n_perm, 1, Y.shape[1])), Y[0] + np.cumsum(D[idx], axis=1)], axis=1)
        obs = _steps(Y, pos)
    elif method == "levels":
        X = np.c_[np.ones(n), np.arange(n)]
        R = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        idx = np.array([rng.permutation(n) for _ in range(n_perm)])
        Ys = R[idx]
        obs = _steps(R, pos)  # the trend adds the same constant to every step, so test the deviation
    else:
        raise ValueError(method)
    return pd.DataFrame(obs, index=dates, columns=panel.columns), _steps(Ys, pos)


def pvalues(obs, null):
    """Two-sided permutation p-values, (1 + #{|Delta*| >= |Delta|}) / (N + 1), pooling the null over the
    dates (under either null every candidate date has the same distribution)."""
    ref = np.abs(null).reshape(-1, null.shape[-1])
    o = np.abs(obs.to_numpy())
    tol = 1e-12 + 1e-9 * o[:, None, :]                       # equal steps must tie despite rounding
    p = (1 + (ref[None, :, :] >= o[:, None, :] - tol).sum(axis=1)) / (len(ref) + 1)
    return pd.DataFrame(p, index=obs.index, columns=obs.columns)


def joint_pvalues(obs, null, metrics=None):
    """Does a date move a set of metrics, taken together, more than a random date?

    S(t) = sum over metrics of |Delta_m(t)| / sd_m, with sd_m the null standard deviation of the metric's
    step; the null of S uses the same joint permutations, so correlated metrics are not double counted."""
    metrics = list(obs.columns) if metrics is None else list(metrics)
    cols = [list(obs.columns).index(m) for m in metrics]
    nl = null[..., cols]
    sd = nl.reshape(-1, len(cols)).std(axis=0)
    s_obs = (np.abs(obs[metrics].to_numpy()) / sd).sum(axis=1)
    s_null = (np.abs(nl) / sd).sum(axis=-1).ravel()
    return pd.Series([(1 + (s_null >= s - 1e-12).sum()) / (len(s_null) + 1) for s in s_obs], index=obs.index)


def calibrated(panel, dates, metrics_sets=None, n_perm=20000, seed=0):
    """p-values under both nulls and their maximum, per date and metric; and joint p-values (maximum
    of the two nulls) for each named set of metrics. Returns (p_changes, p_levels, p, joint)."""
    out, joint = {}, {}
    for method in ("changes", "levels"):
        obs, nul = null_steps(panel, dates, method, n_perm, seed)
        out[method] = pvalues(obs, nul)
        for name, ms in (metrics_sets or {}).items():
            joint.setdefault(name, []).append(joint_pvalues(obs, nul, ms))
    p = np.maximum(out["changes"], out["levels"])
    joint = pd.DataFrame({k: np.maximum(*v) for k, v in joint.items()})
    return out["changes"], out["levels"], p, joint


def smallest_p(n_seasons):
    """The smallest p-value the "changes" null allows, and so a floor for the larger of the two. The step uses
    three of the n - 1 changes, d_t once doubled and its two neighbours interchangeably, which leaves
    (n - 1) x C(n - 2, 2) equally likely values: 1/495 for twelve seasons."""
    return 1 / ((n_seasons - 1) * comb(n_seasons - 2, 2))


def exact_p_changes(y, t):
    """Exact two-sided p-value of the step at t under the "changes" null, over every ordered choice of three changes."""
    d = np.diff(y.to_numpy(float))
    i = list(y.index).index(t) - 1                              # d[i] is the change into season t
    a, b, c = np.array(list(permutations(range(len(d)), 3))).T
    null, obs = np.abs(d[a] + 2 * d[b] + d[c]) / 2, abs(d[i - 1] + 2 * d[i] + d[i + 1]) / 2
    return float(np.mean(null >= obs * (1 - 1e-9) - 1e-12))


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
