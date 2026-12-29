# %% [markdown]
# # 15 · Positive control: how large a structural shock would the design detect?
# The main result is that neither event changed the structure of the network. That is only informative if
# the design would have flagged a real change. Here we plant structural shocks of known size in the
# observed season networks (paid layer), from the event season on, and run the same pipeline on them: the
# seven topology metrics against their nulls, the rank among nine candidate dates (notebook 04), the
# robustness rule with its two coverage controls (notebook 05) and the calibrated p-value (notebook 14).
#
# **Shocks** (src/planted.py). Four rewire a share f of each season's links and keep every club's number of
# sellers and buyers, in the full, tracked-only and balanced networks alike; each is aimed at one metric:
#
# * two-way trading (reciprocity): one-way links are answered;
# * closed triangles (clustering): clubs that share a partner trade with each other;
# * tighter blocs (modularity): links between two Louvain communities move inside them;
# * a denser elite (top-20 rich club): links move between the 20 clubs with most partners.
#
# The fifth is the hub of H2: for every link through which the Saudi clubs buy, they get f new links on which
# they sell to clubs elsewhere. It adds links and changes degrees.
#
# **Number of randomisations.** The four rewiring shocks keep all degrees, so the null of the observed network
# is also theirs and its mean over 1,000 randomisations is reused at no loss (src/panel.py). Only
# where a shock changes degrees (the hub, and the undirected projection under two-way trading, where a pair
# counts as one link) is the null redrawn, and the draws are pooled over the planted networks of the same
# size: 96 for the hub (8 networks),
# and 60 for the rich club and modularity under two-way trading, which are not that shock's target.
#
# **Limits.** Only increases are planted, on top of the observed change, so the size needed depends on
# how close the metric already was to the threshold; that is why both event dates are used.

# %%
import os, sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import beta
from IPython.display import Image
import style; style.apply()
from networks import balanced_panel, load_clean, season_graphs, SEASONS
from metrics import undirected_simple
from panel import load_panels
from planted import Z_METRICS, planted_cell, raw_metrics, restrict
from steptest import bh, calibrated, smallest_p, step

df, clubs = load_clean()
league = clubs.set_index("club_id").league.to_dict()
SAUDI = {c for c, l in league.items() if l == "SA1"}
NETS = {"all": None, "tracked": set(clubs.club_id), "balanced": balanced_panel(df)}
G = {s: restrict(g) for s, g in season_graphs(df, "paid", clubs).items()}

DATES = list(range(2016, 2025))
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}
TOPO = [f"{m}_x" for m in Z_METRICS]
SHARES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]   # share of the season's links that is rewired
HUB = [0.5, 1, 2, 4, 8]                                 # new Saudi sales links per Saudi purchase link
REWIRING = ["reciprocity", "clustering", "modularity", "rich_club20"]
N_SEEDS = 30
N_HUB = 8   # the hub needs fresh nulls, so fewer networks with 12 null draws each
N_JOBS = int(os.environ.get("N_JOBS", 6))  # every cell is seeded, so the results do not depend on it

# %% [markdown]
# ## 1. The unplanted networks reproduce the main analysis

# %%
def x_row(raw, null):
    """The seven panel entries (excess over the null mean) from raw values and the {metric: mean} of their null."""
    return {f"{m}_x": raw[m] - null[m] for m in Z_METRICS}

stored = {n: load_panels()[k] for n, k in (("all", "baseline"), ("tracked", "tracked"), ("balanced", "balanced"))}
NULL = {(n, s): {m: P.loc[s, f"{m}_null_mean"] for m in Z_METRICS}
        for n, P in stored.items() for s in SEASONS}
RAW = {n: pd.DataFrame({s: raw_metrics(restrict(G[s], NETS[n])) for s in SEASONS}).T for n in NETS}
PANEL = {n: pd.DataFrame({s: x_row(RAW[n].loc[s], NULL[n, s]) for s in SEASONS}).T for n in NETS}
for n in NETS:
    assert np.allclose(PANEL[n][TOPO], stored[n][TOPO])

def ranks(P):
    d = pd.DataFrame({t: step(P, t) for t in DATES}).abs()
    return d.apply(lambda row: [(row >= v).sum() for v in row], axis=1, result_type="broadcast").astype(int)

check = pd.read_csv(style.TAB / "significance_all_dates.csv")
for n, col in [("all", "rank_baseline"), ("tracked", "rank_tracked"), ("balanced", "rank_balanced")]:
    R = ranks(PANEL[n])
    assert all(R.loc[r.metric, r.date] == r[col] for _, r in check[check.metric.isin(TOPO)].iterrows())
print("unplanted panel and ranks identical to notebooks 04 and 05")

# %% [markdown]
# ## 2. Plant the shocks and measure every network
# A shock at an event lasts from the event season to 2025/26, with the same f every season.

# %%
def cell(shock, f, seed, s):
    c = planted_cell(G[s], shock, f, 1000 * seed + s, NETS, SAUDI,
                     range(12 * seed, 12 * seed + (12 if shock == "hub" else 2)))
    if shock == "hub":
        c["position"] = saudi_position(c.pop("graph"))
    return (shock, f, seed, s), c

def saudi_position(g):
    """Betweenness rank of the Saudi league among tracked leagues (as in notebook 03) and the number of Saudi clubs
    among the 5% with most partners (as in notebook 10)."""
    node = lambda n: f"L:{league[n]}" if n in league else n
    H = nx.Graph((node(u), node(v)) for u, v in g.edges if node(u) != node(v))
    b = pd.Series(nx.betweenness_centrality(H, weight=None))
    rank = b[[n for n in b.index if isinstance(n, str)]].rank(ascending=False)["L:SA1"]
    k = pd.Series(dict(undirected_simple(g).degree())).sort_values(ascending=False, kind="stable")
    return rank, len(SAUDI & set(k.index[:int(np.ceil(0.05 * len(k)))]))

jobs = [(k, f, i, s) for k in REWIRING for f in SHARES for i in range(N_SEEDS) for s in range(EVENTS["Neymar"], 2026)]
jobs += [("hub", f, i, s) for f in HUB for i in range(N_HUB) for s in range(EVENTS["Ronaldo"], 2026)]
cells = dict(Parallel(N_JOBS)(delayed(cell)(*j) for j in jobs))

pooled = {}  # fresh null draws, pooled over the seeds of one shock size
for (k, f, _, s), c in cells.items():
    for n in NETS:
        for m, v in c["nets"][n]["null"].items():
            pooled.setdefault((k, f, s, n), {}).setdefault(m, []).extend(v)
pooled = {key: {m: np.mean(v) for m, v in d.items()} for key, d in pooled.items()}

# %% [markdown]
# ## 3. Does the design flag them?
# A metric is **flagged** if it passes the robustness rule at the event (at least 5% of the raw level, rank ≤ 2 on all
# clubs, on tracked clubs and on the balanced panel). q is the Benjamini–Hochberg value of the
# metric among the 26 event tests, with the money metrics at their observed p.

# %%
money_p = pd.read_csv(style.TAB / "calibrated_steps.csv").query("kind == 'money'").p.to_numpy()

def judge(P, R, t):
    rk = {n: ranks(P[n])[t] for n in NETS}
    _, _, p, _ = calibrated(P["all"], DATES)
    q = pd.Series(bh(np.r_[p.loc[t], p.loc[[e for e in EVENTS.values() if e != t][0]], money_p])[:len(TOPO)], TOPO)
    rows = []
    for m in TOPO:
        d = step(P["all"][m], t)
        pct = d / abs(R["all"][m.removesuffix("_x")].loc[[t - 2, t - 1]].mean())
        top2 = all(rk[n][m] <= 2 for n in NETS)
        rule = abs(pct) >= 0.05 and top2
        rows.append({"metric": m, "delta": d, "pct_change": pct, **{f"rank_{n}": rk[n][m] for n in NETS},
                     "moves": rk["all"][m] <= 2, "top2_everywhere": top2, "rule": rule, "flagged": rule,
                     "p": p.loc[t, m], "q": q[m]})
    return pd.DataFrame(rows)

def planted_panels(k, f, seed, t):
    P, R = {n: PANEL[n].copy() for n in NETS}, {n: RAW[n].copy() for n in NETS}
    for s in range(t, 2026):
        for n in NETS:
            raw = cells[k, f, seed, s]["nets"][n]["raw"]
            P[n].loc[s] = x_row(raw, {**NULL[n, s], **pooled.get((k, f, s, n), {})})
            R[n].loc[s] = raw
    return P, R

out = []
for ev, t in EVENTS.items():
    j = judge(PANEL, RAW, t)
    for k in REWIRING + (["hub"] if ev == "Ronaldo" else []):
        out.append(j.assign(event=ev, shock=k, f=0.0, seed=0, links=0, feasible=True))
        for f in (HUB if k == "hub" else SHARES):
            for i in range(N_HUB if k == "hub" else N_SEEDS):
                c = [cells[k, f, i, s] for s in (t, t + 1)]
                out.append(judge(*planted_panels(k, f, i, t), t).assign(
                    event=ev, shock=k, f=f, seed=i, links=c[0]["links"], feasible=all(x["full"] for x in c)))
out = pd.concat(out)
res = (out.groupby(["event", "shock", "f", "metric"], sort=False)
          .agg(links=("links", "mean"), feasible=("feasible", "all"), delta=("delta", "mean"),
               pct_change=("pct_change", "mean"), moves=("moves", "mean"), top2_everywhere=("top2_everywhere", "mean"), rule=("rule", "mean"),
               flagged=("flagged", "mean"), p_median=("p", "median"), q_median=("q", "median"), q_min=("q", "min"))
          .reset_index())
res["target"] = res.metric == res.shock + "_x"
# Detection counts and their exact (Clopper-Pearson) 95% intervals: how far the few draws pin down the rate
res["draws"] = np.where(res["f"] == 0, 1, np.where(res["shock"] == "hub", N_HUB, N_SEEDS))
res["detected"] = (res.flagged * res.draws).round().astype(int)
res["rate_lo"] = beta.ppf(0.025, res.detected, res.draws - res.detected + 1).clip(0)
res["rate_hi"] = beta.ppf(0.975, res.detected + 1, res.draws - res.detected)
res.loc[res.detected == 0, "rate_lo"] = 0.0
res.loc[res.detected == res.draws, "rate_hi"] = 1.0
res["share_of_links"] = res.links / res.event.map({e: G[t].number_of_edges() for e, t in EVENTS.items()})
res.to_csv(style.TAB / "positive_control.csv", index=False)
res[res.target].drop(columns=["metric", "target"]).round(3)

# %% [markdown]
# ### Smallest shock flagged in at least 80% of the random draws
# The smallest f from which every larger feasible f is flagged too. It is 0 where the observed rise is itself flagged
# (clustering at Neymar's date).

# %%
rows = []
for (ev, k), g in res[res.target & res.feasible].groupby(["event", "shock"], sort=False):
    g = g.sort_values("f")
    row = {"event": ev, "shock": k, "largest_feasible_f": g.f.max()}
    for name, ok in [("flagged", g.flagged >= 0.8), ("p05", g.p_median < 0.05), ("q05", g.q_median < 0.05)]:
        tail = ok[::-1].cummin()[::-1]
        row[f"f_{name}"] = g.f[tail].min()
        if name == "flagged":
            row["links_flagged"] = g.links[tail].min()
    rows.append(row)
smallest = pd.DataFrame(rows)
smallest.to_csv(style.TAB / "positive_control_smallest.csv", index=False)
smallest

# %% [markdown]
# ### The most that the calibrated test can show
# Add an arbitrarily large constant to one metric from the event season on, and leave everything else as
# observed: the p and q that the test gives to the largest possible lasting shock. All p-values are
# exact, so none can fall below the floor that twelve seasons set (1/495).

# %%
limit = []
for ev, t in EVENTS.items():
    for m in TOPO:
        P = {n: PANEL[n].copy() for n in NETS}
        P["all"].loc[t:, m] += 1000 * PANEL["all"][m].std()
        _, _, p, _ = calibrated(P["all"], DATES)
        ps = [p.loc[e, x] for e in EVENTS.values() for x in TOPO]
        i = list(EVENTS).index(ev) * len(TOPO) + TOPO.index(m)
        limit.append({"event": ev, "metric": m, "p": p.loc[t, m], "q": bh(np.r_[ps, money_p])[i], "p_floor": smallest_p(len(SEASONS))})
limit = pd.DataFrame(limit)
limit.to_csv(style.TAB / "positive_control_limit.csv", index=False)
limit.round(4)

# %% [markdown]
# ### The hub shock, and the measures that the report uses for it

# %%
E23 = list(G[2023].edges)
obs = {"links_2023": len(E23), "saudi_links_2023": sum(u in SAUDI or v in SAUDI for u, v in E23),
       "saudi_buys_2023": sum(v in SAUDI and u not in SAUDI for u, v in E23),
       "saudi_sells_2023": sum(u in SAUDI and v not in SAUDI for u, v in E23),
       "saudi_clubs_balanced": len(SAUDI & NETS["balanced"])}
hub = [{"f": 0.0, "season": s, "seed": 0, "links": 0, "betweenness_rank": r, "top5pct_clubs": k}
       for s in range(2023, 2026) for r, k in [saudi_position(G[s])]]
hub += [{"f": f, "season": s, "seed": i, "links": c["links"], "betweenness_rank": c["position"][0],
         "top5pct_clubs": c["position"][1]} for (k, f, i, s), c in cells.items() if k == "hub"]
hub = pd.DataFrame(hub).groupby(["f", "season"]).agg(
    links=("links", "mean"), betweenness_rank=("betweenness_rank", "mean"), rank_min=("betweenness_rank", "min"),
    rank_max=("betweenness_rank", "max"), top5pct_clubs=("top5pct_clubs", "mean")).reset_index()
# a metric counts as evidence of the hub only if it is not already flagged without one
already = set(out[(out.shock == "hub") & (out.f == 0) & out.flagged].metric)
flag = out[(out.shock == "hub") & ~out.metric.isin(already)].groupby(["f", "seed"]).flagged.any().groupby("f").mean()
hub["new_metric_flagged"] = hub.f.map(flag)
hub = hub.assign(**obs)
hub.to_csv(style.TAB / "positive_control_hub.csv", index=False)
hub.round(2)

# %%
from matplotlib.colors import LinearSegmentedColormap
NAMES = {"reciprocity": "Two-way trading", "clustering": "Closed triangles", "rich_club20": "Denser elite",
         "modularity": "Tighter blocs"}
cmap = LinearSegmentedColormap.from_list("seq", ["#f0efec", style.SEQ[1], style.SEQ[4]])
fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_WIDTH, 2.2), gridspec_kw={"width_ratios": [1.2, 1.2, 1]},
                         layout="constrained")
xs = [0.0] + SHARES
for ax, (ev, title) in zip(axes, [("Neymar", "(a) Neymar's date"), ("Ronaldo", "(b) Saudi date")]):
    g = res[(res.event == ev) & res.target & (res.shock != "hub")]
    M = g.pivot(index="shock", columns="f", values="flagged").loc[list(NAMES), xs]
    F = g.pivot(index="shock", columns="f", values="feasible").loc[list(NAMES), xs]
    ax.imshow(M.where(F).to_numpy(float), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(NAMES)):
        for j in range(len(xs)):
            v = M.iat[i, j]
            if not F.iat[i, j] or 0 < v < 1:  # only the mixed cells need a number
                ax.text(j, i, f"{100 * v:.0f}" if F.iat[i, j] else "–", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 and F.iat[i, j] else style.INK)
    ax.set_xticks(np.arange(len(xs) + 1) - 0.5, minor=True); ax.set_yticks(np.arange(5) - 0.5, minor=True)
    ax.grid(False); ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="both", length=0)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(["0", ".5", "1", "2", "3", "5", "7.5", "10"], fontsize=7.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(NAMES.values() if ev == "Neymar" else [], fontsize=8.5)
    ax.set_title(title, fontsize=10); ax.set_xlabel("Links rewired (%)", fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
ax = axes[2]
pos = np.arange(len(HUB) + 1)
for s, c, mk in [(2023, style.ORANGE, "o"), (2024, style.BLUE, "s")]:
    g = hub[hub.season == s]
    ax.fill_between(pos, g.rank_min, g.rank_max, color=c, alpha=0.15, lw=0)
    ax.plot(pos, g.betweenness_rank, color=c, marker=mk, ms=4, lw=1.6, label=f"{s % 100}/{s % 100 + 1}")
ax.set_xticks(pos); ax.set_xticklabels(["0", ".5", "1", "2", "4", "8"], fontsize=8)
ax.set_ylim(32, 0); ax.set_yticks([1, 10, 20, 30]); ax.tick_params(axis="y", labelsize=8)
ax.set_title("(c) Saudi hub", fontsize=10); ax.set_xlabel("Sales added per purchase", fontsize=9)
ax.set_ylabel("Betweenness rank\n(of 32 leagues)", fontsize=9); ax.legend(fontsize=8, loc="upper left", handlelength=1.4, borderaxespad=0.1)
style.save(fig, "fig_positive_control")
Image(str(style.FIG / "fig_positive_control.png"))

# %% [markdown]
# ### The main figure of the report: what changed at each event, and the two robust changes season by season

# %%
def main_figure():
    P = pd.read_csv(style.TAB / "shock_metric_panel.csv", index_col=0)
    sg = pd.read_csv(style.TAB / "significance_check.csv")
    robust = {(r.metric, EVENTS[r.event]) for r in sg[sg.significant].itertuples()}
    labels = {"log_fees": "Total fees", "median_log_premium": "Median premium", "gini_spending": "Gini of spending",
              "top20_buyer_share": "Top-20 buyers' share", "non_big5_buyer_share": "Spent outside Big-5",
              "big5_seller_share": "Received by Big-5", "reciprocity_x": "Two-way trading", "clustering_x": "Clustering",
              "assortativity_x": "Assortativity", "rich_club20_x": "Rich club", "modularity_x": "Modularity",
              "avg_path_x": "Path length", "giant_frac_x": "Giant component"}
    COL = {2017: style.BLUE, 2023: style.ORANGE}
    MARK = {2017: ("o", 1.0), 2023: ("D", 0.62)}  # shape, area factor: the events stay distinct in greyscale
    fig = plt.figure(figsize=(style.TEXT_WIDTH, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.62, wspace=0.28)
    a = fig.add_subplot(gs[:, 0])
    ypos = [i + (0.8 if i > 5 else 0) for i in range(len(labels))]
    for y, m in zip(ypos, labels):
        sd = P[m].diff().std()
        d = {t: abs(step(P[m], t)) / sd for t in DATES}
        a.scatter([d[t] for t in DATES if t not in COL], [y] * (len(DATES) - 2), s=17, color="#bdbcb6", zorder=2)
        for t, c in COL.items():
            r = (m, t) in robust
            a.scatter(d[t], y, s=(62 if r else 40) * MARK[t][1], marker=MARK[t][0], color=c, edgecolor=style.INK if r else "white", lw=1.7 if r else 0.6,
                      zorder=4 if r else 3)
    a.axhline(5.9, color=style.INK, lw=0.8)
    a.set_yticks(ypos); a.set_yticklabels(labels.values(), fontsize=10.5); a.invert_yaxis(); a.set_xlim(-0.1, None)
    for lab, (m, t) in zip(a.get_yticklabels(), [(m, None) for m in labels]):
        if any(m == r[0] for r in robust):
            lab.set_fontweight("bold")
    a.text(1, 5.45, "money", ha="right", va="center", fontsize=10.5, color=style.INK2, transform=a.get_yaxis_transform())
    a.text(1, 6.3, "structure", ha="right", va="center", fontsize=10.5, color=style.INK2, transform=a.get_yaxis_transform())
    a.set_xlabel("Size of the change (in typical\nseason-to-season changes)", fontsize=10.5)
    a.set_title("(a) All thirteen measures", fontsize=11, loc="left")
    B = load_panels()
    for k, (m, scale, t, title) in enumerate([("clustering", 100, 2017, "(b) Clustering (%)"),
                                              ("non_big5_buyer_share", 100, 2023, "(c) Spent outside Big-5 (%)")]):
        x = fig.add_subplot(gs[k, 1])
        y = B["baseline"]
        if k == 0:
            x.plot(y.index, scale * y.clustering_raw, color=style.INK, lw=1.8, marker="o", ms=3.5)
            x.plot(y.index, scale * y.clustering_null_mean, color=style.GREY, lw=1.5, ls="--")
            x.text(2025.2, 0.25, "random networks", fontsize=10, color=style.INK2, ha="right", va="center")
            x.set_ylim(0, 3)
        else:
            x.plot(y.index, scale * y[m], color=style.INK, lw=1.8, marker="o", ms=3.5)
            x.plot(y.index, scale * B["no_saudi"][m], color=style.ORANGE, lw=1.5, ls="--")
            x.text(2025.2, 8.5, "without Saudi clubs", fontsize=10, color="#b8450f", ha="right", va="center")
            x.set_ylim(0, 45)
        x.axvspan(t - 0.5, t + 1.5, color=COL[t], alpha=0.17, lw=0)
        x.set_xticks([2014, 2017, 2020, 2023]); x.set_xticklabels(["14/15", "17/18", "20/21", "23/24"], fontsize=10)
        x.tick_params(axis="y", labelsize=10); x.set_title(title, fontsize=11, loc="left"); x.set_xlim(2013.6, 2025.4)
    dot = lambda c, e="white", w=0.6, mk="o", ms=7.5: plt.Line2D([], [], ls="", marker=mk, ms=ms, color=c, mec=e, mew=w)
    fig.legend([dot(style.BLUE), dot(style.ORANGE, mk="D", ms=6), dot("#bdbcb6"), dot("white", style.INK, 1.7)],
               ["Neymar", "Saudi surge", "Seven other dates", "Robust"], ncol=4, loc="lower center",
               bbox_to_anchor=(0.47, -0.14), fontsize=10.5, handletextpad=0.1, columnspacing=1.4)
    return fig

fig = main_figure()
style.save(fig, "fig_main_comparison")
Image(str(style.FIG / "fig_main_comparison.png"))

# %% [markdown]
# **Reading.** The first figure shows, for each planted shock size, whether its target metric passes the robustness
# rule (blue: in all random draws; grey: in none; a number: in that
# per cent of them; "–": too few suitable links for a shock that large). The rule is sensitive to a rewiring of a
# few per cent of the links towards two-way trading, triangles or the elite, and insensitive to tighter blocs, where
# the size condition on raw modularity binds. A Saudi hub is not flagged reliably at any
# size tried (up to eight new sales per purchase link); it shows in the league's betweenness rank instead. After the correction for 26 tests, the
# calibrated test never reaches q < 0.05, even for an unlimited shock to one metric
# (tables/positive_control_limit.csv), so its q-values cannot support either answer.
