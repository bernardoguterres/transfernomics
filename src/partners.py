"""Who trades with whom, before and after a date: repeated links and league-to-league mixing (notebook 16)."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from nulls import rewire_directed


def links(d: pd.DataFrame) -> set[tuple[int, int]]:
    """Distinct directed links seller -> buyer in a table of transfers."""
    return set(zip(d.src.astype(int), d.dst.astype(int)))


def link_turnover(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """Three shares of the links that are present in both windows (A before a date, B after it):
    repeated |A & B| / |B| of the later links, survival |A & B| / |A| of the earlier ones (1 - survival is the share
    dissolved), and Jaccard overlap |A & B| / |A | B|. When the market grows, the first and the second differ."""
    a, b = links(before), links(after)
    k = len(a & b)
    return {"links_before": len(a), "links_after": len(b), "links_both": k, "repeated": k / len(b),
            "survival": k / len(a), "dissolved": 1 - k / len(a), "jaccard": k / len(a | b)}


def repeated_links(before: pd.DataFrame, after: pd.DataFrame, n_null: int = 50) -> dict:
    """`link_turnover`, and the mean share of repeated links when the later network is rewired with the same in- and
    out-degrees."""
    old, new = links(before), links(after)
    G = nx.DiGraph(sorted(new))
    null = [len(old & set(rewire_directed(G, seed=i).edges())) / len(new) for i in range(n_null)]
    return {**link_turnover(before, after), "repeated_null": float(np.mean(null))}


def _tv(code, post, k):
    """Total variation distance between the league-pair shares of the links with post False and True."""
    return 0.5 * np.abs(np.bincount(code[post], minlength=k) / post.sum()
                        - np.bincount(code[~post], minlength=k) / (~post).sum()).sum()


def mixing_shift_equal(before: pd.DataFrame, after: pd.DataFrame, league: dict, n_before: int, n_after: int,
                       n_draws: int = 400, seed: int = 0) -> float:
    """The excess shift of `mixing_shift` on random samples of n_before and n_after links, averaged over draws.
    With more links the distance is measured with less noise, so dates are only comparable at equal numbers."""
    pair = lambda e: (league.get(e[0], "untracked"), league.get(e[1], "untracked"))
    a, b = sorted(links(before)), sorted(links(after))
    code, names = pd.factorize(pd.Series([pair(e) for e in a + b]))
    ca, cb = code[:len(a)], code[len(a):]
    post = np.r_[np.zeros(n_before, bool), np.ones(n_after, bool)]
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_draws):
        c = np.r_[rng.choice(ca, n_before, replace=False), rng.choice(cb, n_after, replace=False)]
        out.append(_tv(c, post, len(names)) - _tv(c, rng.permutation(post), len(names)))
    return float(np.mean(out))


def mixing_shift(before: pd.DataFrame, after: pd.DataFrame, league: dict, n_shuffle: int = 1000, seed: int = 0) -> dict:
    """Total variation distance between the league-pair shares of the links before and after a date, and its
    excess over the mean of `n_shuffle` shuffles of the links between the two windows."""
    pair = lambda e: (league.get(e[0], "untracked"), league.get(e[1], "untracked"))
    a, b = sorted(links(before)), sorted(links(after))
    code, names = pd.factorize(pd.Series([pair(e) for e in a + b]))
    post = np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)]
    tv = lambda q: _tv(code, q, len(names))
    rng = np.random.default_rng(seed)
    null = np.array([tv(rng.permutation(post)) for _ in range(n_shuffle)])
    obs = tv(post)
    return {"mix_shift": obs, "mix_null": null.mean(), "mix_excess": obs - null.mean(),
            "mix_p": (1 + (null >= obs).sum()) / (n_shuffle + 1)}
