"""How often does the robustness rule of the report pass when the dates mean nothing?

The rule keeps a change of at least 5% that is one of the two largest of nine dates on all clubs, on tracked clubs and
on the balanced panel. Here the seasons are put in random order, with the same order for every metric and network, under
the two null models of `steptest.py`, and the rule is applied to every order.

    python src/rule_rate.py   -> tables/rule_rate.csv   (a few seconds)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from networks import ROOT, SEASONS  # noqa: E402
from panel import LEVEL, LOG_RATIO, MONEY, TOPO, load_panels  # noqa: E402

NETS = ("baseline", "tracked", "balanced")
METRICS = MONEY + TOPO
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]
EVENTS = [DATES.index(2017), DATES.index(2023)]
N_PERM = 20000


def values(P: dict[str, pd.DataFrame]) -> np.ndarray:
    """Networks x seasons x (the 13 metrics, then the raw level behind each)."""
    return np.stack([np.c_[P[n][METRICS], P[n][[LEVEL.get(m, m) for m in METRICS]]] for n in NETS]).astype(float)


def rule(Y: np.ndarray) -> np.ndarray:
    """Which changes pass, for (..., networks, seasons, 26) values: (..., dates, 13)."""
    k = len(METRICS)
    pos = [SEASONS.index(t) for t in DATES]
    step = np.stack([(Y[..., i, :] + Y[..., i + 1, :] - Y[..., i - 2, :] - Y[..., i - 1, :]) / 2 for i in pos], axis=-2)
    level = np.stack([(Y[..., i - 2, k:] + Y[..., i - 1, k:]) / 2 for i in pos], axis=-2)
    size = np.abs(step[..., :k])
    rank = (size[..., None, :, :] >= size[..., :, None, :] - 1e-12).sum(axis=-2)
    excess = np.array([m.endswith("_x") for m in METRICS])          # else the step in the level itself (fees in euros)
    ratio = np.array([m in LOG_RATIO for m in METRICS])             # logs of a ratio, as in panel.step_pct
    share = np.abs(np.where(ratio, np.expm1(np.where(ratio, step[..., :k], 0)),
                            np.where(excess, step[..., :k], step[..., k:]) / np.where(ratio, 1, level)))
    return (rank <= 2).all(axis=-3) & (share[..., 0, :, :] >= 0.05)


def shuffled(A: np.ndarray, null: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """n random orders: of the season-to-season changes, or of the deviations from a linear trend."""
    if null == "changes":
        d = np.diff(A, axis=1)
        idx = np.array([rng.permutation(d.shape[1]) for _ in range(n)])
        rest = A[:, :1] + np.cumsum(np.stack([x[idx] for x in d], axis=1), axis=2)
        return np.concatenate([np.broadcast_to(A[:, :1], (n, *A[:, :1].shape)), rest], axis=2)
    X = np.c_[np.ones(A.shape[1]), np.arange(A.shape[1])]
    fit = X @ np.linalg.pinv(X) @ A
    idx = np.array([rng.permutation(A.shape[1]) for _ in range(n)])
    return fit + np.stack([x[idx] for x in A - fit], axis=1)


if __name__ == "__main__":
    A = values(load_panels())
    rows = [{"null": "observed", "robust_per_date": rule(A).sum(axis=1).mean(),
             "any_at_a_date": rule(A).any(axis=1).mean(), "any_at_an_event": rule(A)[EVENTS].any()}]
    for null in ("changes", "levels"):
        r = rule(shuffled(A, null, N_PERM, np.random.default_rng(1)))
        rows.append({"null": null, "robust_per_date": r.sum(axis=2).mean(), "any_at_a_date": r.any(axis=2).mean(),
                     "any_at_an_event": r[:, EVENTS].any(axis=(1, 2)).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "tables" / "rule_rate.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())
