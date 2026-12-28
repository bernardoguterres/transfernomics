# %% [markdown]
# # 09 · The paid layer as a temporal network: time-respecting reachability
# Every paid transfer is a dated event. Money can only be passed on after it has been received, so the
# relevant paths are **time-respecting**: chains of transfers with strictly increasing dates
# (`src/temporal.py`). For each season we compute, on the paid layer,
#
# * **temporal reachability** R: share of ordered club pairs (i, j) joined by a time-respecting path,
#   in the **money** direction (buyer -> seller: where a fee can travel) and the **player** direction
#   (seller -> buyer: where a player could be passed on);
# * **temporal efficiency** (lecture 15): mean of 1 / (fewest hops of a time-respecting path);
# * the **static** counterparts on the same links with time ignored;
# * a **time-shuffled null**: the season's dates are permuted across its transfers (50 times). This keeps
#   the static network and the calendar of transfer windows exactly, so z = (R - <R_null>) / sd measures
#   only the effect of the order of transfers, not the growth of the data.
#
# Steps at each event are ranked against the nine candidate dates (Eq. 4 of the report), and the
# three-part significance test (size >= 5%, rank <= 2, and rank <= 2 on the tracked-only network and
# balanced panel) is applied as in notebook 05.
#
# **Saudi clubs as intermediaries.** Among pairs of non-Saudi clubs, how much temporal reachability is
# lost when the Saudi clubs are removed? A hub would carry many time-respecting paths between other
# clubs; a sink almost none. The loss is compared with removing the same number of non-Saudi clubs
# matched on total fees (100 draws, as in the removal experiment of notebook 03).

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import style; style.apply()
from networks import balanced_panel, load_clean, SEASONS, season_label
from temporal import hop_distances, pair_summary

df, clubs = load_clean()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
TRACKED = set(clubs.club_id)
paid = df[df.paid].copy()
paid["day"] = (paid.date - pd.Timestamp("2000-01-01")).dt.days.astype(np.int64)
BALANCED = balanced_panel(df)
NETS = {"baseline": None, "tracked": TRACKED, "balanced": BALANCED}
DIRS = {"money": ("dst", "src"), "player": ("src", "dst")}
N_NULL, N_DRAWS = 50, 100
CANDS = list(range(2016, 2025))
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}


def season_events(s, keep=None):
    e = paid[paid.season == s]
    if keep is not None:
        e = e[e.src.isin(keep) & e.dst.isin(keep)]
    return e


def measure(e, direction, drop=frozenset(), pairs_exclude=frozenset(), null_seed=None):
    """Temporal and static reach/efficiency on events e. Nodes are all clubs in e; pairs exclude
    `pairs_exclude`; events touching `drop` are removed (the clubs stay as unreachable endpoints)."""
    a, b = DIRS[direction]
    nodes = pd.unique(e[["src", "dst"]].to_numpy().ravel())
    idx = pd.Series(np.arange(len(nodes)), index=nodes)
    keep = ~(e.src.isin(drop) | e.dst.isin(drop))
    ee = e[keep]
    u, v = idx[ee[a]].to_numpy(), idx[ee[b]].to_numpy()
    t = ee.day.to_numpy()
    if null_seed is not None:
        t = np.random.default_rng(null_seed).permutation(t)
    rows = np.flatnonzero(~pd.Index(nodes).isin(list(pairs_exclude)))
    D = hop_distances(u, v, t, len(nodes))
    out = {f"t_{k}": x for k, x in pair_summary(D, rows).items()}
    if null_seed is None:
        S = hop_distances(u, v, None, len(nodes))
        out.update({f"s_{k}": x for k, x in pair_summary(S, rows).items()})
    out["clubs"], out["events"] = len(rows), int(keep.sum())
    return out


def with_null(e, direction, **kw):
    obs = measure(e, direction, **kw)
    nul = pd.DataFrame([measure(e, direction, null_seed=1000 + i, **kw) for i in range(N_NULL)])
    for k in ["reach", "efficiency"]:
        mu, sd = nul[f"t_{k}"].mean(), nul[f"t_{k}"].std()
        obs[f"null_{k}"], obs[f"z_{k}"] = mu, (obs[f"t_{k}"] - mu) / sd
    return obs


# %% [markdown]
# ## 1. Season series: all clubs, and non-Saudi pairs with and without Saudi clubs

# %%
rows = []
for net, keep in NETS.items():
    for s in SEASONS:
        e = season_events(s, keep)
        for d in DIRS:
            variants = {"all": {}} if net != "baseline" else {
                "all": {}, "nonsa_with": {"pairs_exclude": SAUDI},
                "nonsa_without": {"pairs_exclude": SAUDI, "drop": SAUDI}}
            for var, kw in variants.items():
                rows.append({"net": net, "season": s, "direction": d, "variant": var, **with_null(e, d, **kw)})
    print(net, "done")
ts = pd.DataFrame(rows)
ts.to_csv(style.TAB / "temporal_reach_seasons.csv", index=False)
ts[(ts.net == "baseline") & (ts.variant == "all")].pivot(index="season", columns="direction",
                                                          values=["t_reach", "s_reach", "z_reach"]).round(4)

# %% [markdown]
# ## 2. Step at each event, ranked against the nine dates, with the significance test

# %%
def steps(y):
    return pd.Series({c: y.loc[[c, c + 1]].mean() - y.loc[[c - 2, c - 1]].mean() for c in CANDS})


def rank_of(d, t):
    return int((d.abs() >= abs(d[t])).sum())


out = []
for d in DIRS:
    for var in ["all", "nonsa_without"]:
        for metric in ["z_reach", "z_efficiency", "t_reach"]:
            ranks = {}
            for net in NETS:
                sel = ts[(ts.net == net) & (ts.direction == d) & (ts.variant == (var if net == "baseline" else "all"))]
                if net != "baseline" and var != "all":
                    continue
                y = sel.set_index("season")[metric]
                ranks[net] = (steps(y), y)
            dl, y = ranks["baseline"]
            raw = ts[(ts.net == "baseline") & (ts.direction == d) & (ts.variant == var)].set_index("season")
            raw_y = raw["t_reach"]
            for ev, t in EVENTS.items():
                before = raw_y.loc[[t - 2, t - 1]].mean()
                pct = (raw_y.loc[[t, t + 1]].mean() - before) / before
                r = {"direction": d, "variant": var, "metric": metric, "event": ev, "delta": dl[t],
                     "rank": rank_of(dl, t), "pct_change_reach": pct}
                for net in ["tracked", "balanced"]:
                    r[f"rank_{net}"] = rank_of(ranks[net][0], t) if net in ranks else np.nan
                r["significant"] = bool(abs(pct) >= 0.05 and r["rank"] <= 2 and
                                        all(r.get(f"rank_{n}", 99) <= 2 for n in ["tracked", "balanced"]))
                if var != "all":
                    r["significant"] = np.nan
                out.append(r)
            # every date's step, for the descriptive "which date changes most" statement
            for c in CANDS:
                out.append({"direction": d, "variant": var, "metric": metric, "event": f"date_{c}",
                            "delta": dl[c], "rank": rank_of(dl, c)})
st = pd.DataFrame(out)
st.to_csv(style.TAB / "temporal_reach_steps.csv", index=False)
st[st.event.isin(EVENTS) & (st.metric == "z_reach")].round(3)

# %% [markdown]
# ## 3. Saudi clubs as intermediaries vs strength-matched clubs

# %%
inter = []
rng = np.random.default_rng(9)
for s in [2023, 2024, 2025]:
    e = season_events(s)
    strength = pd.concat([e.groupby("src").fee.sum(), e.groupby("dst").fee.sum()], axis=1).fillna(0).sum(1)
    sa_here = [c for c in strength.index if c in SAUDI]
    non = strength.drop(sa_here)
    bins = pd.qcut(non.rank(method="first"), 20, labels=False)
    sa_bins = pd.Series([int(min(19, (non < strength[c]).mean() * 20)) for c in sa_here]).value_counts()
    cand = {b: non.index[bins == b].to_numpy() for b in sa_bins.index}
    for d in DIRS:
        base = measure(e, d, pairs_exclude=SAUDI)
        cut = measure(e, d, pairs_exclude=SAUDI, drop=SAUDI)
        loss_sa = 1 - cut["t_reach"] / base["t_reach"]
        losses = []
        for i in range(N_DRAWS):
            X = set(np.concatenate([rng.choice(cand[b], size=n, replace=False) for b, n in sa_bins.items()]))
            b0 = measure(e, d, pairs_exclude=X)
            b1 = measure(e, d, pairs_exclude=X, drop=X)
            losses.append(1 - b1["t_reach"] / b0["t_reach"])
        losses = np.array(losses)
        inter.append({"season": s, "direction": d, "saudi_clubs": len(sa_here), "loss_saudi": loss_sa,
                      "loss_null_mean": losses.mean(), "loss_null_lo": np.percentile(losses, 2.5),
                      "loss_null_hi": np.percentile(losses, 97.5),
                      "z": (loss_sa - losses.mean()) / losses.std(),
                      "share_null_above": float((losses >= loss_sa).mean())})
inter = pd.DataFrame(inter)
inter.to_csv(style.TAB / "temporal_saudi_intermediary.csv", index=False)
inter.round(4)

# %% [markdown]
# ## 4. Figure

# %%
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
base = ts[(ts.net == "baseline")]
fig, axes = plt.subplots(1, 2, figsize=(0.85 * style.TEXT_WIDTH, 2.45), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
ax.axhline(0, color=style.INK2, lw=0.8)
for d, col, mk in [("money", style.BLUE, "o"), ("player", style.AQUA, "s")]:
    a = base[(base.direction == d) & (base.variant == "all")].set_index("season")
    w = base[(base.direction == d) & (base.variant == "nonsa_without")].set_index("season")
    ax.plot(a.index, a.z_reach, color=col, marker=mk, ms=3.5)
    ax.plot(w.index, w.z_reach, color=col, ls=(0, (2.5, 1.5)), lw=1.3, alpha=0.9)
style.event_lines(ax, labels=False)
ax.set_xticks([2014, 2017, 2020, 2023])
ax.set_xticklabels(["14/15", "17/18", "20/21", "23/24"])
ax.set_xlim(2013.6, 2025.4)
ax.set_ylabel("Reachability $z$ vs\ntime-shuffled dates")
ax.set_title("(a) Reachability by season", loc="left")
ax.legend(handles=[Line2D([], [], color=style.BLUE, marker="o", ms=3.5, label="Money"),
                   Line2D([], [], color=style.AQUA, marker="s", ms=3.5, label="Player"),
                   Line2D([], [], color=style.GREY, ls=(0, (2.5, 1.5)), lw=1.3, label="Saudi removed")],
          loc="upper left", fontsize=8.5, ncol=1, labelspacing=0.25, handlelength=1.8, borderaxespad=0.2)
ax.set_ylim(min(-4.2, base.z_reach.min() - 0.5), max(13.5, base.z_reach.max() + 4.5))  # room for the legend
ax = axes[1]
x = np.arange(3)
for k, (d, col, mk) in enumerate([("money", style.BLUE, "o"), ("player", style.AQUA, "s")]):
    r = inter[inter.direction == d].set_index("season")
    off = (k - 0.5) * 0.34
    ax.bar(x + off, 100 * (r.loss_null_hi - r.loss_null_lo), bottom=100 * r.loss_null_lo, width=0.26,
           color=style.GRID, edgecolor=style.GREY, lw=0.6, zorder=1)
    ax.scatter(x + off, 100 * r.loss_saudi, color=col, marker=mk, zorder=3, s=24)
ax.set_xticks(x)
ax.set_xticklabels(["23/24", "24/25", "25/26"])
ax.set_ylabel("Reach between other\nclubs lost (%)")
ax.set_ylim(-1, 38)
ax.set_title("(b) Removing Saudi clubs", loc="left")
ax.legend(handles=[Line2D([], [], color=style.BLUE, marker="o", ls="", ms=5, label="Saudi, money"),
                   Line2D([], [], color=style.AQUA, marker="s", ls="", ms=5, label="Saudi, player"),
                   Patch(facecolor=style.GRID, edgecolor=style.GREY, lw=0.6, label="Fee-matched clubs")],
          loc="upper right", fontsize=8.5, ncol=1, handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(w_pad=1.5)
style.save(fig, "fig_temporal")
