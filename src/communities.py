"""Do communities persist across a date, and is the Saudi clubs' community still the same one?

That most Saudi clubs share a community does not show that the community itself lasted: its other members could all be new.
For every date, Louvain is run on the two seasons before it and the two from it (all permanent moves, weighted by the number
of players, as in notebook 03) with N_SEEDS seeds each, and the clubs present in both windows are compared:

    ari         adjusted Rand index between the partitions before and after, mean over all pairs of seeds
                (1 = the same groups, 0 = as similar as random groups of the same sizes)
    ari_seeds   the same between two seeds of one window: what the algorithm's own randomness allows at most
    saudi_*     share of the Saudi clubs of a window in their main community
    company     Jaccard overlap of the *other* clubs in that main community before and after

    python src/communities.py   -> tables/community_persistence.csv   (about a minute on 8 cores)
"""
from __future__ import annotations

import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metrics import undirected_simple  # noqa: E402
from networks import ROOT, SEASONS, build_graph, load_clean  # noqa: E402

N_SEEDS = 20
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]


def partition(job) -> dict:
    """{club: community} for one network and seed."""
    U, seed = job
    return {n: i for i, c in enumerate(nx.community.louvain_communities(U, weight="weight", seed=seed)) for n in c}


def main_group(p: dict, members: set) -> tuple[set, float]:
    """The clubs in the community that holds most of `members`, and the share of the members in it."""
    here = pd.Series({n: c for n, c in p.items() if n in members})
    top = here.value_counts().sort_index().idxmax()
    return {n for n, c in p.items() if c == top}, float((here == top).mean())


def compare(A: list[dict], B: list[dict], members: set) -> dict:
    both = sorted(set(A[0]) & set(B[0]))
    f = lambda p: [p[n] for n in both]
    ari = [adjusted_rand_score(f(a), f(b)) for a in A for b in B]
    own = [adjusted_rand_score(f(x), f(y)) for P in (A, B) for x, y in combinations(P, 2)]
    ga, gb, others = [main_group(a, members) for a in A], [main_group(b, members) for b in B], set(both) - members
    company = [len(x & y & others) / max(1, len((x | y) & others)) for x, _ in ga for y, _ in gb]
    return {"clubs_both": len(both), "ari": np.mean(ari), "ari_seeds": np.mean(own),
            "saudi_before": np.mean([s for _, s in ga]), "saudi_after": np.mean([s for _, s in gb]),
            "company": np.mean(company), "company_lo": np.quantile(company, 0.025), "company_hi": np.quantile(company, 0.975)}


if __name__ == "__main__":
    df, clubs = load_clean()
    saudi = set(clubs[clubs.group == "Saudi"].club_id)
    starts = sorted({t - 2 for t in DATES} | set(DATES))                  # every two-season window that is used
    nets = {s: undirected_simple(build_graph(df, [s, s + 1], "movement")) for s in starts}
    jobs = [(nets[s], seed) for s in starts for seed in range(1, N_SEEDS + 1)]
    with ProcessPoolExecutor(min(int(os.environ.get("WORKERS", 8)), os.cpu_count() or 1)) as ex:
        parts = list(ex.map(partition, jobs))
    P = {s: parts[i * N_SEEDS:(i + 1) * N_SEEDS] for i, s in enumerate(starts)}
    out = pd.DataFrame([{"date": t, **compare(P[t - 2], P[t], saudi)} for t in DATES])
    out["rank_ari"] = out.ari.rank(method="min").astype(int)                                   # 1 = the least similar
    out.round(6).to_csv(ROOT / "tables" / "community_persistence.csv", index=False)
    print(out.round(3).to_string())
