# %% [markdown]
# # 04 · Part C — Comparing the two shocks
# The same panel of **money** and **topology** metrics is computed for every season (paid layer).
# Five topology metrics are expressed as their excess over the mean of 1,000 degree-preserving randomisations,
# so a change in them cannot simply reflect "more transfers happened"; path length and giant-component
# share enter as raw values, and total fees in logs.
#
# **Units.** The first version of this test used z-scores and euros. Both grow with the market: the null's
# standard deviation shrinks as the network grows, so the same rewiring gives a larger z in a later season, and
# the same percentage change is more euros. The dates could then not be compared fairly, so both units were
# changed (`src/panel.py`). Section C2b reports what the old units would have given.
#
# **Test (dates, windows and ranking fixed before looking at the results).** For each metric and each candidate event season *t*
# (16/17 … 24/25), the step change Δ(t) = mean(t, t+1) − mean(t−2, t−1). The real events are
# t = 17/18 (Neymar) and t = 23/24 (first window after Ronaldo). We report the rank of |Δ| at the
# real event among all 9 candidate dates (1 = the largest change anywhere in the series) — a
# placebo-date test that needs no parametric model of 12 data points.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from IPython.display import Image
import style; style.apply()
from networks import load_clean, season_graphs, SEASONS, season_label
from metrics import undirected_simple
from nulls import rewire_undirected
from panel import MONEY, NULLED, TOPO, load_panels, step_change, step_pct, step_rank

df, clubs = load_clean()
GP = season_graphs(df, "paid", clubs)

# %% [markdown]
# ## C1. Metric panel per season

# The panel is computed once, by `src/panel.py`, for all clubs and for the three control networks, and every
# notebook reads it from there. Close ranks need many randomisations: with 100 the noise in the null decides them.

# %%
PANELS = load_panels()
panel = PANELS["baseline"][["total_fees_bn"] + MONEY + TOPO]
panel.to_csv(style.TAB / "shock_metric_panel.csv")
panel.rename(index=season_label).round(3)

# %% [markdown]
# ## C2. Step change at each event vs every other possible date (placebo dates)

# %%
LABELS = {"log_fees": "Total fees (log)", "median_log_premium": "Median premium (fee ÷ value)",
          "gini_spending": "Gini of spending", "top20_buyer_share": "Top-20 buyers' share",
          "non_big5_buyer_share": "Share spent outside Big-5", "big5_seller_share": "Share received by Big-5",
          "reciprocity_x": "Reciprocity", "clustering_x": "Clustering", "assortativity_x": "Assortativity",
          "rich_club20_x": "Rich club, top 20", "modularity_x": "Modularity", "avg_path_x": "Avg path length",
          "giant_frac_x": "Giant component share"}
CANDIDATES = list(range(2016, 2025))
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}

step = step_change

res = []
for m in MONEY + TOPO:
    y = panel[m]
    deltas = pd.Series({t: step(y, t) for t in CANDIDATES})
    sd = y.diff().std()  # season-to-season variability, to put metrics on one scale
    for ev, t in EVENTS.items():
        rank = int((deltas.abs() >= abs(deltas[t])).sum())
        res.append({"metric": m, "kind": "money" if m in MONEY else "topology", "event": ev,
                    "delta": deltas[t], "delta_std": deltas[t] / sd, "rank_of_9": rank,
                    "pct_change": step_pct(PANELS["baseline"], m, t)})
res = pd.DataFrame(res)
res.to_csv(style.TAB / "shock_step_tests.csv", index=False)
res.pivot(index="metric", columns="event", values=["delta_std", "rank_of_9"]).loc[MONEY + TOPO].round(2)

# %% [markdown]
# ## C2b. What z-scores and euros would have given
# The same rule (at least 5%, and one of the two largest steps on all clubs, tracked clubs and the balanced
# panel), with each metric in the unit used here and in the one that grows with the market.

# %%
rows = []
for m, old in [("log_fees", "total_fees_bn")] + [(f"{k}_x", f"{k}_z") for k in NULLED]:
    for unit, col in (("fair", m), ("grows with the market", old)):
        for ev, t in EVENTS.items():
            rk = {f"rank_{n}": step_rank(PANELS[n][col], t)[1] for n in ("baseline", "tracked", "balanced")}
            rows.append({"metric": m, "unit": unit, "event": ev, "delta": step_change(PANELS["baseline"][col], t), **rk,
                         "passes": abs(step_pct(PANELS["baseline"], m, t)) >= 0.05 and max(rk.values()) <= 2})
units = pd.DataFrame(rows)
units.to_csv(style.TAB / "unit_sensitivity.csv", index=False)
units[units.passes].round(3)

# %% [markdown]
# ## C3. Classification: which kind of shock was each?
# A metric "moves" at an event if its step change is the largest or second-largest of the 9
# candidate dates (rank ≤ 2 ⇒ an empirical one-sided level of 2/9 ≈ 0.22 per metric; we read the
# pattern across metrics rather than any single one).

# %%
cls = (res.assign(moves=res.rank_of_9 <= 2)
          .groupby(["event", "kind"]).agg(metrics=("metric", "size"), moved=("moves", "sum"),
                                         mean_abs_std_delta=("delta_std", lambda x: x.abs().mean())))
cls.to_csv(style.TAB / "shock_classification.csv")
cls.round(2)

# %%
order = MONEY + TOPO
mat = res.pivot(index="metric", columns="event", values="delta_std").loc[order, ["Neymar", "Ronaldo"]]
rk = res.pivot(index="metric", columns="event", values="rank_of_9").loc[order, ["Neymar", "Ronaldo"]]
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", ["#256abf", "#f0efec", "#e34948"])
lim = np.nanmax(np.abs(mat.values))
fig, ax = plt.subplots(figsize=(4.25, 3.5))      # drawn at the size it is printed
im = ax.imshow(mat.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        r = int(rk.values[i, j])
        val = f"{mat.values[i, j]:+.1f}".replace("-", "\u2212")  # typographic minus
        ax.text(j, i, f"{val}  (rank {r})", ha="center", va="center", fontsize=9.5,
                color=style.INK, fontweight="bold" if r <= 2 else "normal")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Neymar\n17/18–18/19\nvs 15/16–16/17", "Saudi spending surge\n23/24–24/25\nvs 21/22–22/23"], fontsize=9.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS[m] for m in order], fontsize=9.5)
ax.axhline(len(MONEY) - 0.5, color=style.INK, lw=1.2)
ax.text(1.62, (len(MONEY) - 1) / 2, "MONEY", rotation=90, va="center", fontsize=9, color=style.INK2,
        transform=ax.transData)
ax.text(1.62, len(MONEY) + (len(TOPO) - 1) / 2, "TOPOLOGY", rotation=90, va="center", fontsize=9,
        color=style.INK2, transform=ax.transData)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.12)
cb.set_label("Step change, in units of the metric's\ntypical season-to-season change", fontsize=9)
cb.ax.tick_params(labelsize=9)
style.save(fig, "fig_shock_comparison")
Image(str(style.FIG / "fig_shock_comparison.png"))

# %% [markdown]
# ### Season-by-season view of the key metrics

# %%
KEY = [("total_fees_bn", "Total fees (EUR bn)"), ("non_big5_buyer_share", "Share of fees spent outside Big-5"),
       ("rich_club20_x", "Rich club, top 20 (excess over null)"), ("modularity_x", "Modularity (excess over null)")]
fig, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.2), sharex=True)
for ax, (k, t) in zip(axes.flat, KEY):
    ax.plot(panel.index, panel[k], color=style.BLUE, marker="o", ms=3)
    style.event_lines(ax, labels=False); ax.set_title(t, fontsize=10)
    if k.endswith("_x"): ax.axhline(0, color=style.INK2, lw=0.8)
for ax in axes[1]:
    ax.set_xticks([2014, 2017, 2020, 2023]); ax.set_xticklabels(["14/15", "17/18", "20/21", "23/24"])
fig.text(0.5, -0.01, "Dashed grey lines: Neymar (17/18) and Ronaldo (22/23)", ha="center", fontsize=8.5, color=style.INK2)
fig.tight_layout()
style.save(fig, "fig_key_metrics")
Image(str(style.FIG / "fig_key_metrics.png"))

# %% [markdown]
# ## C4. Attribution: are the post-2023 changes caused by the Saudi clubs?
# Recompute the metrics that moved at the Ronaldo event with the 21 Saudi clubs removed. If the
# change disappears, it is attributable to the Saudi cluster; if it persists, it reflects a wider
# trend (or coverage growth).

# %%
att = pd.concat([PANELS[k].loc[2019:, ["modularity_x", "clustering_x", "non_big5_buyer_share"]].reset_index().assign(network=lab)
                 for k, lab in (("baseline", "all clubs"), ("no_saudi", "Saudi clubs removed"))], ignore_index=True)
att.to_csv(style.TAB / "saudi_attribution.csv", index=False)
piv = att.pivot(index="season", columns="network").rename(index=season_label)
piv.round(3)

# %%
def step_tbl(col):
    out = {}
    for lab in ["all clubs", "Saudi clubs removed"]:
        y = att[att.network == lab].set_index("season")[col]
        out[lab] = y.loc[[2023, 2024]].mean() - y.loc[[2021, 2022]].mean()
    return out
pd.DataFrame({c: step_tbl(c) for c in ["modularity_x", "clustering_x", "non_big5_buyer_share"]}).T.round(3)

# %% [markdown]
# **Reading.** Most of the rise in modularity around the Ronaldo event persists when the Saudi clubs are
# removed, so it is not mainly a Saudi effect, and it fails on the balanced panel (notebook 05).
# The shift of spending away from Big-5 buyers, by contrast, roughly halves without the Saudi clubs —
# that part *is* a Saudi effect: the Saudi entry moved spending to a peripheral sink that buys players
# but rarely sells them on, and does not broker onward flows. The Neymar-era rise in the concentration of
# spending (Gini) is small and does not survive the coverage controls (notebook 05), so we do not claim it.

# %% [markdown]
# ## C5. Descriptive counts across candidate dates
# Compare the joint counts with the counts at other dates. The overlapping windows and
# correlated metrics do not supply independent observations for a binomial test.

# %%
rank_by_date = {}
for m in MONEY + TOPO:
    y = panel[m]
    d = pd.Series({t: step(y, t) for t in CANDIDATES})
    rank_by_date[m] = {t: int((d.abs() >= abs(d[t])).sum()) for t in CANDIDATES}
R = pd.DataFrame(rank_by_date).T
cal = pd.DataFrame({"moved_money": (R.loc[MONEY] <= 2).sum(), "moved_topology": (R.loc[TOPO] <= 2).sum()})
cal["moved_total"] = cal.moved_money + cal.moved_topology
cal["rank_among_dates"] = cal.moved_total.rank(ascending=False, method="min").astype(int)
cal["topology_rank_among_dates"] = cal.moved_topology.rank(ascending=False, method="min").astype(int)
cal.index = [season_label(t) for t in cal.index]
cal.to_csv(style.TAB / "shock_calibration.csv")
cal

# %% [markdown]
# ## C6. The date with the most topology changes: 2022/23
# The step at 2022/23 compares 2022/23–2023/24 with 2020/21–2021/22, so its before-window contains
# the COVID season. Recompute the topology metrics that move at this date with the Saudi clubs
# removed: if the step persists, it is not a Saudi effect.

# %%
TOP_DATE = int(cal.moved_topology.idxmax().split("/")[0]) + 2000
moved_here = [m for m in TOPO if R.loc[m, TOP_DATE] <= 2]

t22 = pd.concat([PANELS[k].reset_index().assign(network=lab)
                 for k, lab in (("baseline", "all clubs"), ("no_saudi", "Saudi clubs removed"))], ignore_index=True)
step22 = []
for m in moved_here:
    row = {"metric": m, "date": season_label(TOP_DATE), "rank_of_9": int(R.loc[m, TOP_DATE])}
    for lab in ["all clubs", "Saudi clubs removed"]:
        y = t22[t22.network == lab].set_index("season")[m]
        row[lab] = y.loc[[TOP_DATE, TOP_DATE + 1]].mean() - y.loc[[TOP_DATE - 2, TOP_DATE - 1]].mean()
    step22.append(row)
step22 = pd.DataFrame(step22)
step22.to_csv(style.TAB / "step_top_date_attribution.csv", index=False)
step22.round(3)

# %% [markdown]
# **Reading.** Every topology metric that moves at 2022/23 keeps its sign and most of its size without the
# Saudi clubs, so this step is not a Saudi effect. Paths also became shorter after the COVID seasons, but not more
# than in random networks with the same degrees. Assortativity rose well beyond its level before COVID.

# %%
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.6))
xs = np.arange(len(cal))
colors = [style.BLUE if i == "17/18" else (style.ORANGE if i == "23/24" else style.GREY) for i in cal.index]
ax.bar(xs, cal.moved_money, color=colors, width=0.6, label="money metrics")
ax.bar(xs, cal.moved_topology, bottom=cal.moved_money, color=colors, width=0.6, alpha=0.45, label="topology metrics")
for i, lab in enumerate(cal.index):
    if lab in ("17/18", "23/24"):
        ax.text(i, cal.moved_total.iloc[i] + 0.15, "Neymar" if lab == "17/18" else "Saudi surge", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels(cal.index)
ax.set_xlabel("Candidate event season (first season after the step)")
ax.set_ylabel("Metrics that 'move'\n(rank ≤ 2 of 9)")
ax.set_ylim(0, cal.moved_total.max() + 1.5)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=style.GREY, label="money metrics"), Patch(color=style.GREY, alpha=0.45, label="topology metrics")],
          loc="upper left", fontsize=9)
style.save(fig, "fig_shock_calibration")
Image(str(style.FIG / "fig_shock_calibration.png"))

# %% [markdown]
# The joint counts are descriptive rankings across windows, with ties.

# %% [markdown]
# ## Rich-club spectrum before and after each event
# The panel above tracks the rich club of the top 20 clubs only. Here we compute the full spectrum
# (Zhou & Mondragón 2004; Colizza et al. 2006): phi(k) is the link density among clubs with degree > k in the
# undirected paid layer of each two-season window, and rho(k) = phi(k) / <phi_null(k)> over 30
# degree-preserving randomisations. rho > 1 means the best-connected clubs trade with each other more
# than their degrees alone imply. Curves are plotted against the number of clubs in the rich club, n(k),
# so that windows of different size can be compared; only clubs sets of at least 10 are kept.

# %%
from networks import build_graph, WINDOWS


def phi_spectrum(U, min_size=10):
    deg = dict(U.degree())
    out = {}
    for k in sorted(set(deg.values())):
        S = [n for n, d in deg.items() if d > k]
        if len(S) < min_size:
            break
        out[k] = (2 * U.subgraph(S).number_of_edges() / (len(S) * (len(S) - 1)), len(S))
    return out


league_of = clubs.set_index("club_id").league.to_dict()
rc_rows, rc_saudi = [], []
for w in ["neymar_pre", "neymar_post", "ronaldo_pre", "ronaldo_post"]:
    U = undirected_simple(build_graph(df, WINDOWS[w], "paid", clubs))
    real = phi_spectrum(U)
    nulls = [phi_spectrum(rewire_undirected(U, seed=i)) for i in range(30)]
    for k, (p, n) in real.items():
        nv = np.array([x[k][0] for x in nulls if k in x])
        rc_rows.append({"window": w, "k": k, "n": n, "phi": p, "rho": p / nv.mean(),
                        "rho_lo": p / np.quantile(nv, 0.975), "rho_hi": p / np.quantile(nv, 0.025)})
    ranked = sorted(U.nodes, key=lambda c: (-U.degree(c), -U.degree(c, weight="weight")))
    rc_saudi.append({"window": w, **{f"saudi_top{t}": sum(league_of.get(c) == "SA1" for c in ranked[:t])
                                     for t in (50, 100, 200)}})
rc = pd.DataFrame(rc_rows)
rc.to_csv(style.TAB / "rich_club_spectrum.csv", index=False)


def rho_at(w, n_target):
    """rho interpolated (in log n) at a rich club of n_target clubs."""
    g = rc[rc.window == w].sort_values("n")
    return float(np.interp(np.log(n_target), np.log(g.n), g.rho))


rc_sum = pd.DataFrame([{"window": w, **{f"rho_top{t}": rho_at(w, t) for t in (25, 50, 100)}}
                       for w in rc.window.unique()]).merge(pd.DataFrame(rc_saudi), on="window")
rc_sum.to_csv(style.TAB / "rich_club_summary.csv", index=False)
rc_sum.round(3)

# %% [markdown]
# ## Weighted rich club, season by season
# The spectrum above counts links only. Opsahl et al. (2008) ask the weighted question: do the clubs
# that spend and receive the most (highest strength) exchange a larger share of the biggest fees than
# chance would give them? phi_w(top n) is the money among the n highest-strength clubs divided by the
# sum of the same number of largest fees anywhere in the network; rho_w = phi_w / <phi_w> over 50
# reshufflings of the fees on the fixed links (the topology is kept, only the money is moved). It is
# therefore a *money* measure on a fixed structure. We compute it per season, for all clubs and with
# Saudi clubs removed, and apply the same step test as above (two seasons after vs two before, ranked
# against the 9 candidate dates).

# %%
from metrics import weighted_rich_club_top
from nulls import shuffle_weights

wrc_rows = []
for s in SEASONS:
    U = undirected_simple(build_graph(df, [s], "paid", clubs))
    V = U.copy()
    V.remove_nodes_from([c for c in U if league_of.get(c) == "SA1"])
    row = {"season": s}
    for tag, H in [("all", U), ("no_saudi", V)]:
        for n in (50, 100):
            real = weighted_rich_club_top(H, n)
            nv = np.array([weighted_rich_club_top(shuffle_weights(H, seed=i), n) for i in range(50)])
            row[f"rho_w{n}_{tag}"] = real / nv.mean()
            row[f"z_w{n}_{tag}"] = (real - nv.mean()) / nv.std()
    wrc_rows.append(row)
wrc = pd.DataFrame(wrc_rows).set_index("season")
wrc.to_csv(style.TAB / "rich_club_weighted.csv")

wsteps = []
for col in [c for c in wrc.columns if c.startswith("rho_w")]:
    d = pd.Series({t: step(wrc[col], t) for t in CANDIDATES})
    for ev, t in EVENTS.items():
        base = wrc[col].loc[[t - 2, t - 1]].mean()
        wsteps.append({"metric": col, "event": ev, "pre": base, "post": wrc[col].loc[[t, t + 1]].mean(),
                       "delta": d[t], "pct_change": d[t] / base, "rank_of_9": int((d.abs() >= abs(d[t])).sum()),
                       "top_date": int(d.abs().idxmax())})
wsteps = pd.DataFrame(wsteps)
wsteps.to_csv(style.TAB / "rich_club_weighted_steps.csv", index=False)
wsteps.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_WIDTH, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
axes[1].sharey(axes[0])
panels = [("Neymar", "neymar_pre", "neymar_post", style.BLUE),
          ("Saudi surge", "ronaldo_pre", "ronaldo_post", style.ORANGE)]
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
for i, (ax, (title, pre, post, col)) in enumerate(zip(axes[:2], panels)):
    for w, lab, c, ls in [(pre, "before", style.GREY, "--"), (post, "after", col, "-")]:
        g = rc[rc.window == w].sort_values("n")
        ax.fill_between(g.n, g.rho_lo, g.rho_hi, color=c, alpha=0.18, lw=0)
        ax.plot(g.n, g.rho, color=c, ls=ls, lw=1.8, label=lab)
    ax.axhline(1, color="black", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(1000, 10)
    ax.xaxis.set_major_locator(FixedLocator([1000, 100, 10]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1000", "100", "10"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.8, 2.6)
    ax.set_title(f"({'ab'[i]}) {title}", fontsize=10)
    ax.set_xlabel("Clubs in the rich club, n")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
axes[0].set_ylabel(r"Normalised rich-club $\rho$")
axes[1].tick_params(labelleft=False)
ax = axes[2]
x = wrc.index.to_numpy()
ax.plot(x, wrc.rho_w50_all, color="black", lw=1.8, marker="o", ms=3, label="all clubs")
ax.plot(x, wrc.rho_w50_no_saudi, color=style.ORANGE, lw=1.4, ls="--", label="no Saudi clubs", zorder=3)
for t, c in [(2017, style.BLUE), (2023, style.ORANGE)]:
    ax.axvline(t - 0.5, ymax=0.6, color=c, lw=0.9, alpha=0.7)  # stops below the legend
ax.axhline(1, color="black", lw=0.6)
ax.set_xticks([2015, 2019, 2023])
ax.set_xticklabels(["15/16", "19/20", "23/24"])
ax.set_xlabel("Season")
ax.set_ylabel(r"Weighted $\rho_w$")
ax.set_title("(c) Money, top 50", fontsize=10)
ax.set_xlim(2013.6, 2025.4); ax.set_ylim(0.95, 2.15)
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout(w_pad=1.6)
style.save(fig, "fig_rich_club")
Image(str(style.FIG / "fig_rich_club.png"))

# %% [markdown]
# **Reading.** Both before and after each event the best-connected clubs trade with each other more than
# their degrees imply (rho > 1, rising towards the top), and the curves after each event lie on or
# within the null range of the curves before it at the same club-set size: neither event changed the
# shape of the elite core.
