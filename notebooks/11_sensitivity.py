# %% [markdown]
# # 11 · Sensitivity to window choices, and the reciprocity rise near Neymar
# Two choices in the main analysis are fixed: the step test compares **two** seasons after a date with
# two before it (notebook 04, Eq. 4 of the report), and the temporal network is cut into **seasons**
# (July to June, notebook 09). Here both are varied.
#
# 1. **Width of the comparison window**, k = 1, 2 or 3 seasons on each side, for all 13 metrics of the
#    panel and the same three-part significance rule (size >= 5%, rank <= 2, and rank <= 2 on the
#    tracked-only network and balanced panel). With k = 1 there are 11 candidate dates, with k = 3 only 7,
#    so "top two" is stricter for k = 1 and looser for k = 3.
# 2. **How time is cut for time-respecting paths**: the summer window alone (transfers dated May-October),
#    the winter window alone (November-April), calendar years (the January window of one season followed
#    by the summer window of the next), and two seasons pooled, so that chains can cross the season break.
#    Each is labelled by the season in which it ends up: calendar year Y and the pooled seasons Y-1 and Y
#    are labelled Y. Same measures, nulls and tests as notebook 09.
# 3. **Is the 2017/18 rise in reciprocal paying pairs concentrated on clubs that Neymar's fee reached?**
#    For every benchmark sale of notebook 02, the clubs paid in the first two steps of its cascade (and
#    the seller) are compared with the season before and with degree-preserving rewirings.

# %%
import os, sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx
from joblib import Parallel, delayed
import style
from networks import balanced_panel, load_clean, season_graphs, SEASONS
from panel import MONEY, TOPO, load_panels, step_pct
from nulls import rewire_directed, rewire_undirected, zscore
from temporal import hop_distances, pair_summary
from cascade import benchmark_sales, trace
from clean import SNAPSHOT

df, clubs = load_clean()
BIG5 = set(clubs[clubs.group == "Big-5"].club_id)
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
TRACKED = set(clubs.club_id)
paid = df[df.paid].copy()
paid["day"] = (paid.date - pd.Timestamp("2000-01-01")).dt.days.astype(np.int64)
BALANCED = balanced_panel(df)
NETS = {"baseline": None, "tracked": TRACKED, "balanced": BALANCED}
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}

# %% [markdown]
# ## 1. Width of the comparison window
# All three panels come from `src/panel.py` (1,000 randomisations per season). Percentages as in
# notebook 05.

# %%
PANELS = load_panels()
P = {k: PANELS[k] for k in ("baseline", "tracked", "balanced")}


def step(y, t, k):
    return y.loc[t:t + k - 1].mean() - y.loc[t - k:t - 1].mean()


def rel(y, t, k):
    b = y.loc[t - k:t - 1].mean()
    return (y.loc[t:t + k - 1].mean() - b) / abs(b) if b != 0 else np.nan


rows = []
for k in (1, 2, 3):
    cands = [t for t in SEASONS if t - k >= SEASONS[0] and t + k - 1 <= SEASONS[-1]]
    for m in MONEY + TOPO:
        D = {n: pd.Series({c: step(Q[m], c, k) for c in cands}) for n, Q in P.items()}
        for t in cands:
            r = {"k": k, "n_dates": len(cands), "metric": m, "kind": "money" if m in MONEY else "topology",
                 "date": t, "pct_change": step_pct(P["baseline"], m, t, k)}
            for n, d in D.items():
                r[f"rank_{n}"] = int((d.abs() >= abs(d[t])).sum())
            r["passes"] = bool(abs(r["pct_change"]) >= 0.05 and all(r[f"rank_{n}"] <= 2 for n in P))
            rows.append(r)
sw = pd.DataFrame(rows)
sw.to_csv(style.TAB / "sensitivity_step_width.csv", index=False)
sw[sw.date.isin(EVENTS.values()) & (sw.rank_baseline <= 2)].round(3)

# %%
# Passes at every date, by window width (the k = 2 rows reproduce notebook 05's placebo table)
sw[sw.passes].groupby("k").apply(lambda g: g[["metric", "date", "pct_change"]].round(3).to_dict("records"))

# %% [markdown]
# ## 2. How time is cut for time-respecting paths

# %%
N_NULL_T, N_DRAWS = 50, 100
DIRS = {"money": ("dst", "src"), "player": ("src", "dst")}
summer = paid.date.dt.month.between(5, 10)
SCHEMES = ["summer", "winter", "calendar", "two_seasons"]


def window(scheme, s):
    if scheme == "summer":
        return paid[(paid.season == s) & summer]
    if scheme == "winter":
        return paid[(paid.season == s) & ~summer]
    if scheme == "calendar":
        return paid[paid.date.dt.year == s]
    return paid[paid.season.isin([s - 1, s])]


def labels(scheme):
    # calendar year 2014 and the pooled window ending in 2014 would contain only half the data
    return SEASONS[1:] if scheme in ("calendar", "two_seasons") else SEASONS


def measure(e, direction, drop=frozenset(), pairs_exclude=frozenset(), null_seed=None, static=True):
    a, b = DIRS[direction]
    nodes = pd.unique(e[["src", "dst"]].to_numpy().ravel())
    idx = pd.Series(np.arange(len(nodes)), index=nodes)
    keep = ~(e.src.isin(drop) | e.dst.isin(drop))
    ee = e[keep]
    u, v = idx[ee[a]].to_numpy(), idx[ee[b]].to_numpy()
    t = ee.day.to_numpy()
    if null_seed is not None:
        t = np.random.default_rng(null_seed).permutation(t)
    rows_ = np.flatnonzero(~pd.Index(nodes).isin(list(pairs_exclude)))
    out = {"t_reach": pair_summary(hop_distances(u, v, t, len(nodes)), rows_)["reach"]}
    if null_seed is None and static:
        out["s_reach"] = pair_summary(hop_distances(u, v, None, len(nodes)), rows_)["reach"]
    return out


def with_null(e, direction):
    obs = measure(e, direction)
    nul = np.array([measure(e, direction, null_seed=1000 + i)["t_reach"] for i in range(N_NULL_T)])
    obs["z_reach"] = (obs["t_reach"] - nul.mean()) / nul.std()
    return obs


# a fourth network, all clubs but the Saudi ones, tells whether a step at the Saudi date is a Saudi effect
NETS_T = {**NETS, "no_saudi": set(pd.concat([paid.src, paid.dst]).unique()) - SAUDI}
N_JOBS = int(os.environ.get("N_JOBS", 6))  # every cell and draw has its own seed, so the results do not depend on it
series, cells = [], []
for scheme in SCHEMES:
    for net, keep in NETS_T.items():
        for s in labels(scheme):
            e = window(scheme, s)
            if keep is not None:
                e = e[e.src.isin(keep) & e.dst.isin(keep)]
            for d in DIRS:
                series.append({"scheme": scheme, "net": net, "label": s, "direction": d, "events": len(e)})
                cells.append((e, d))
values = Parallel(N_JOBS)(delayed(with_null)(e, d) for e, d in cells)
series = [{**a, **b} for a, b in zip(series, values)]
tw = pd.DataFrame(series)
tw.to_csv(style.TAB / "temporal_window_series.csv", index=False)
tw[tw.net == "baseline"].pivot_table(index="label", columns=["scheme", "direction"], values="z_reach").round(2)

# %%
def rank_of(d, t):
    return int((d.abs() >= abs(d[t])).sum())


steps_out = []
for scheme in SCHEMES:
    lab = labels(scheme)
    cands = [c for c in lab if c - 2 in lab and c + 1 in lab]
    for d in DIRS:
        sel = {n: tw[(tw.scheme == scheme) & (tw.net == n) & (tw.direction == d)].set_index("label") for n in NETS_T}
        raw_y = sel["baseline"]["t_reach"]
        for metric in ["z_reach", "t_reach"]:
            S = {n: pd.Series({c: step(sel[n][metric], c, 2) for c in cands}) for n in NETS_T}
            for ev, t in EVENTS.items():
                r = {"scheme": scheme, "direction": d, "metric": metric, "event": ev, "n_dates": len(cands),
                     "pct_change_reach": rel(raw_y, t, 2), **{f"rank_{n}": rank_of(S[n], t) for n in NETS_T}}
                r["significant"] = bool(abs(r["pct_change_reach"]) >= 0.05 and all(r[f"rank_{n}"] <= 2 for n in NETS))
                steps_out.append(r)
tws = pd.DataFrame(steps_out)
tws.to_csv(style.TAB / "temporal_window_steps.csv", index=False)
tws.round(3)

# %% [markdown]
# The significance rule uses the baseline, tracked-only and balanced networks; `rank_no_saudi` is the rank
# of the same step with the Saudi clubs removed, for reading whether a change is a Saudi effect.
#
# Saudi clubs as go-betweens under each cut: share of time-respecting reach between non-Saudi clubs lost
# when the Saudi clubs are removed, against 100 draws of non-Saudi clubs matched on total fees (as in
# notebook 09).

# %%


def reach_lost(e, d, X):
    """Share of the time-respecting reach between the other clubs that is lost when the clubs X are removed."""
    return 1 - (measure(e, d, pairs_exclude=X, drop=X, static=False)["t_reach"]
                / measure(e, d, pairs_exclude=X, static=False)["t_reach"])


inter = []
rng = np.random.default_rng(9)
for scheme in SCHEMES:
    for s in [2023, 2024, 2025]:
        e = window(scheme, s)
        strength = pd.concat([e.groupby("src").fee.sum(), e.groupby("dst").fee.sum()], axis=1).fillna(0).sum(axis=1)
        sa_here = [c for c in strength.index if c in SAUDI]
        non = strength.drop(sa_here)
        bins = pd.qcut(non.rank(method="first"), 20, labels=False)
        sa_bins = pd.Series([int(min(19, (non < strength[c]).mean() * 20)) for c in sa_here]).value_counts()
        cand = {b: non.index[bins == b].to_numpy() for b in sa_bins.index}
        for d in DIRS:
            draws = [set(np.concatenate([rng.choice(cand[b], size=min(n, len(cand[b])), replace=False)
                                         for b, n in sa_bins.items()])) for _ in range(N_DRAWS)]
            loss_sa, *losses = Parallel(N_JOBS)(delayed(reach_lost)(e, d, X) for X in [SAUDI, *draws])
            losses = np.array(losses)
            inter.append({"scheme": scheme, "label": s, "direction": d, "saudi_clubs": len(sa_here),
                          "loss_saudi": loss_sa, "loss_null_mean": losses.mean(),
                          "loss_null_lo": np.percentile(losses, 2.5), "loss_null_hi": np.percentile(losses, 97.5),
                          "share_null_above": float((losses >= loss_sa).mean())})
twi = pd.DataFrame(inter)
twi.to_csv(style.TAB / "temporal_window_saudi.csv", index=False)
twi.round(4)

# %% [markdown]
# ## 3. Reciprocal paying pairs and the clubs that Neymar's fee reached

# %%
GS = season_graphs(df, "paid", clubs)


def recip_pairs(g):
    return {tuple(sorted(e)) for e in g.edges if g.has_edge(e[1], e[0])}


obs_pairs = {s: recip_pairs(g) for s, g in GS.items()}
N_NULL = 100  # rewirings per season for the counts of reciprocal pairs
null_pairs = {s: [recip_pairs(rewire_directed(GS[s], seed=i)) for i in range(N_NULL)] for s in SEASONS}


def touching(pairs, F):
    return sum(1 for u, v in pairs if u in F or v in F)


seeds = benchmark_sales(paid, SNAPSHOT)
rows = []
for i, r in seeds.iterrows():
    fl = trace(paid, int(r.src), int(r.dst), r.fee, r.date, seed_index=i)
    F = set(fl.loc[fl.hop.between(0, 2), "receiver"].astype(int))
    s = int(r.season)
    o, o_prev = touching(obs_pairs[s], F), touching(obs_pairs[s - 1], F) if s - 1 in obs_pairs else np.nan
    nul = np.array([touching(p, F) for p in null_pairs[s]])
    nul_prev = np.array([touching(p, F) for p in null_pairs[s - 1]]) if s - 1 in null_pairs else np.array([np.nan])
    rows.append({"seed_index": i, "player": r.player_name, "season": s, "fee_m": r.fee / 1e6, "funded_clubs": len(F),
                 "pairs": o, "pairs_prev": o_prev, "all_pairs": len(obs_pairs[s]),
                 "null_mean": nul.mean(), "z": (o - nul.mean()) / nul.std() if nul.std() > 0 else np.nan,
                 "excess": o - nul.mean(), "excess_prev": o_prev - nul_prev.mean()})
rf = pd.DataFrame(rows)
rf["excess_rise"] = rf.excess - rf.excess_prev
rf["neymar"] = rf.player.eq("Neymar") & rf.season.eq(2017)
rf.to_csv(style.TAB / "reciprocity_funded_sales.csv", index=False)
ney, oth = rf[rf.neymar].iloc[0], rf[~rf.neymar & rf.excess_rise.notna()]
print(f"Neymar: pairs {ney.pairs_prev:.0f} -> {ney.pairs:.0f}, z = {ney.z:.2f}; rise in excess at the "
      f"{100 * (oth.excess_rise < ney.excess_rise).mean():.0f}th percentile of {len(oth)} other sales")
rf[rf.season == 2017].sort_values("fee_m", ascending=False).round(2)
