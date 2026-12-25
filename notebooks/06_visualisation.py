# %% [markdown]
# # 06 · Network visualisations
# 1. League-level flows into the Saudi Pro League before (21/22–22/23) and after (23/24–24/25) the Saudi
#    entry, drawn as a fan with one fixed row per selling league so the two panels are directly comparable.
# 2. Club-level paid network before and after the Saudi entry (160 highest-strength clubs), Saudi links highlighted.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import Image
import style; style.apply()
from networks import load_clean, build_graph, club_names
from metrics import undirected_simple
from clean import load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
grp = clubs.set_index("club_id").group.to_dict()
comp = load_raw()["competitions"].set_index("competition_id")
COUNTRY = comp.country_name.to_dict()
SHORT = {"United States": "MLS (USA)", "Korea, South": "South Korea", "Czech Republic": "Czechia"}

# %% [markdown]
# ## 1. League-level flow network

# %%
def league_flows(seasons, min_fee=1e6):
    d = df[df.paid & df.season.isin(seasons)].copy()
    d["sl"] = d.src.map(lambda c: league.get(c, "UNTR"))
    d["dl"] = d.dst.map(lambda c: league.get(c, "UNTR"))
    f = d[d.sl != d.dl].groupby(["sl", "dl"]).fee.sum()
    G = nx.DiGraph()
    for (u, v), w in f.items():
        if w >= min_fee:
            G.add_edge(u, v, weight=w)
    return G

PRE, POST = [2021, 2022], [2023, 2024]
Gpre, Gpost = league_flows(PRE), league_flows(POST)
nodes = sorted(set(Gpre) | set(Gpost))

def lg_label(code):
    if code == "UNTR":
        return "Untracked"
    c = COUNTRY.get(code, code)
    return SHORT.get(c, c)

def lg_color(code):
    if code == "SA1": return style.ORANGE
    if code in {"GB1", "ES1", "IT1", "L1", "FR1"}: return style.BLUE
    if code == "UNTR": return style.GREY
    return style.AQUA

# Fees paid by Saudi clubs to each selling league (all amounts), and received by them.
def all_fees(seasons, into=True):
    d = df[df.paid & df.season.isin(seasons)]
    sl, dl = d.src.map(lambda c: league.get(c, "UNTR")), d.dst.map(lambda c: league.get(c, "UNTR"))
    m = (dl == "SA1") & (sl != "SA1") if into else (sl == "SA1") & (dl != "SA1")
    return d[m].groupby((sl if into else dl)[m]).fee.sum()
inP, inQ = all_fees(PRE), all_fees(POST)
outP, outQ = all_fees(PRE, into=False), all_fees(POST, into=False)
# rows: every league that received at least EUR 1m from Saudi clubs in either window, largest first
rows = sorted(set(inP[inP >= 1e6].index) | set(inQ[inQ >= 1e6].index),
              key=lambda c: (-inQ.get(c, 0), -inP.get(c, 0), c))

# Fan layout: selling leagues on the left, the Saudi Pro League as one node on the right (area
# proportional to fees paid, same scale in both panels). Each flow of at least EUR 1m is a curve that
# meets the node at its own point on the node's edge, so the curves stay apart; width = fees.
from matplotlib.path import Path
from matplotlib.patches import PathPatch
WMAX, TOT = inQ.max(), inQ.sum()
R_MAX_PT = 17
def pts_per_unit(ax):
    bb = ax.get_window_extent(); (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    f = 72 / ax.figure.dpi
    return bb.width * f / (x1 - x0), bb.height * f / (y1 - y0)

def draw_fan(ax, fin, fout, title):
    n = len(rows); ys = {c: 1 - i / (n - 1) for i, c in enumerate(rows)}
    C = np.array([0.95, 0.5]); rpt = max(R_MAX_PT * 1.3 * np.sqrt(fin.sum() / TOT), 4.5)
    kx, ky = pts_per_unit(ax)
    cs = [c for c in rows if fin.get(c, 0) >= 1e6]
    for c, th in zip(cs, np.linspace(np.deg2rad(118), np.deg2rad(242), len(cs))):
        u = np.array([np.cos(th), np.sin(th)]); L = C + rpt * u / [kx, ky]; P0 = np.array([0.0, ys[c]])
        path = Path([P0, P0 + [0.45, 0], L + 0.25 * kx * u / [kx, ky], L], [Path.MOVETO] + [Path.CURVE4] * 3)
        ax.add_patch(PathPatch(path, fc="none", ec=style.ORANGE, lw=0.5 + 6 * fin[c] / WMAX, alpha=0.85, capstyle="butt"))
    for c in rows:
        w = fin.get(c, 0)
        ax.scatter(0, ys[c], s=16, color=lg_color(c), zorder=3, edgecolor="white", lw=0.4)
        ax.text(-0.55, ys[c], lg_label(c), ha="right", va="center", fontsize=9, color=style.INK)
        ax.text(-0.04, ys[c], (f"€{w/1e6:,.0f}m" if w >= 1e6 else "<€1m") if w > 0 else "–", ha="right", va="center",
                fontsize=8.5, color=style.ORANGE if w >= 1e6 else style.GREY, fontweight="bold" if w >= 100e6 else "normal")
    ax.scatter(*C, s=(2 * rpt) ** 2, color=style.ORANGE, edgecolor="white", linewidth=1.0, zorder=4)
    ax.text(C[0] + rpt / kx + 0.04, C[1], f"Saudi Pro\nLeague\npaid €{fin.sum()/1e6:,.0f}m\nreceived €{fout.sum()/1e6:,.0f}m",
            ha="left", va="center", fontsize=9, color=style.INK, linespacing=1.2)
    ax.set_title(title, fontsize=10.5)

fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 4.6))
for ax in axes:
    ax.set_xlim(-1.25, 1.72); ax.set_ylim(-0.04, 1.04); ax.set_axis_off()
handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
           [("Big-5 league", style.BLUE), ("Other tracked league", style.AQUA), ("Untracked clubs (one node)", style.GREY)]]
handles.append(Line2D([], [], color=style.ORANGE, lw=2, label="Fees paid by Saudi clubs"))
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0), frameon=False,
           handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.6)
draw_fan(axes[0], inP, outP, "Before: 2021/22–2022/23")
draw_fan(axes[1], inQ, outQ, "After: 2023/24–2024/25")
style.save(fig, "fig_league_network")
Image(str(style.FIG / "fig_league_network.png"))

# %%
summary = pd.DataFrame({
    "window": ["before", "after"],
    "league_nodes": [Gpre.number_of_nodes(), Gpost.number_of_nodes()],
    "flows_over_1m": [Gpre.number_of_edges(), Gpost.number_of_edges()],
    "saudi_in_links": [Gpre.in_degree("SA1") if "SA1" in Gpre else 0, Gpost.in_degree("SA1")],
    "saudi_out_links": [Gpre.out_degree("SA1") if "SA1" in Gpre else 0, Gpost.out_degree("SA1")],
    "saudi_spend_m": [Gpre.in_degree("SA1", weight="weight") / 1e6 if "SA1" in Gpre else 0,
                      Gpost.in_degree("SA1", weight="weight") / 1e6],
})
summary.to_csv(style.TAB / "league_network_summary.csv", index=False)
summary.round(1)

# %% [markdown]
# ## 2. Club-level paid network, before and after the Saudi entry
# The 160 clubs with the largest total fees over both windows, placed on a circle grouped by league (Big-5 at the
# top, Saudi Pro League at the bottom). Every club keeps its place in both panels, so the panels differ only in links.

# %%
from matplotlib.path import Path
from matplotlib.patches import PathPatch
U_ = {w: undirected_simple(build_graph(df, s, "paid", clubs, names)) for w, s in (("before", PRE), ("after", POST))}
strength = pd.concat([pd.Series(dict(U.degree(weight="weight"))) for U in U_.values()], axis=1).fillna(0).sum(axis=1)
strength = strength.sort_index().sort_values(ascending=False, kind="stable")
shown = set(strength.index[:160])
H_ = {w: U.subgraph(shown).copy() for w, U in U_.items()}
lg_of = {n: league.get(n, "UNTR") for n in shown}
cnt = pd.Series(lg_of).value_counts().sort_index().sort_values(ascending=False, kind="stable")
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]
others = [l for l in cnt.index if l not in BIG5 + ["SA1", "UNTR"] and cnt[l] >= 5]
block = lambda l: l if l in BIG5 + ["SA1"] + others else "OTHER"
half = (len(others) + 1) // 2
order = ["SA1"] + others[:half] + BIG5 + others[half:] + ["OTHER"]      # clockwise
blocks = {b: sorted([n for n in shown if block(lg_of[n]) == b], key=lambda n: (-strength[n], n)) for b in order}
blocks = {b: v for b, v in blocks.items() if v}
GAP = 2.2
total = sum(len(v) for v in blocks.values()) + GAP * len(blocks)
ang, mid, k = {}, {}, 0.0
for b, v in blocks.items():
    a0 = k
    for n in v:
        ang[n] = -2 * np.pi * k / total; k += 1
    mid[b] = -2 * np.pi * (a0 + (len(v) - 1) / 2) / total
    k += GAP
off = -np.pi / 2 - mid["SA1"]                       # Saudi block centred at the bottom
ang = {n: a + off for n, a in ang.items()}; mid = {b: a + off for b, a in mid.items()}
cpos = {n: np.array([np.cos(a), np.sin(a)]) for n, a in ang.items()}
is_sa = lambda n: lg_of[n] == "SA1"
wmax = max(d["weight"] for H in H_.values() for *_, d in H.edges(data=True))
LAB = {"GB1": "England", "ES1": "Spain", "IT1": "Italy", "L1": "Germany", "FR1": "France",
       "SA1": "Saudi Pro League", "OTHER": "Other clubs"}

def ring(ax, H, title):
    def chord(u, v, **kw):
        p0, p1 = cpos[u], cpos[v]
        ctrl = (p0 + p1) / 2 * 0.15                 # pull the curve towards the centre
        ax.add_patch(PathPatch(Path([p0, ctrl, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none", **kw))
    edges = sorted(H.edges(data=True), key=lambda e: (e[2]["weight"], str(e[:2])))
    for saudi in (False, True):
        for u, v, d in edges:
            if (is_sa(u) or is_sa(v)) == saudi:
                lw = d["weight"] / wmax
                chord(u, v, **(dict(ec=style.ORANGE, lw=0.4 + 2.6 * lw, alpha=0.7, zorder=2) if saudi else
                               dict(ec="#c4c3bd", lw=0.15 + 1.0 * lw, alpha=0.35, zorder=1)))
    st = pd.Series(dict(H.degree(weight="weight")))
    for n in H:
        ax.scatter(*cpos[n], s=3 + 75 * st[n] / SMAX, color=style.GROUP_COLORS[grp.get(n, "Untracked")],
                   edgecolor="white", linewidth=0.3, zorder=3)
    for b, a in mid.items():
        c, sn = np.cos(a), np.sin(a)
        ax.text(1.13 * c, (1.25 if b == "SA1" else 1.13) * sn, LAB.get(b, lg_label(b)), fontsize=9,
                ha="left" if c > 0.25 else ("right" if c < -0.25 else "center"),
                va="bottom" if sn > 0.5 else ("top" if sn < -0.5 else "center"),
                fontweight="bold" if b == "SA1" else "normal", color="#b8450f" if b == "SA1" else style.INK)
        tt = np.linspace(ang[blocks[b][0]], ang[blocks[b][-1]], 30)
        ax.plot(1.06 * np.cos(tt), 1.06 * np.sin(tt), color=style.INK2, lw=1.2)
    ax.set_xlim(-1.72, 1.72); ax.set_ylim(-1.42, 1.3); ax.set_aspect("equal"); ax.set_axis_off()
    ax.set_title(title, fontsize=10.5, pad=2)

SMAX = max(pd.Series(dict(H.degree(weight="weight"))).max() for H in H_.values())
fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.75))
fig.subplots_adjust(0, 0.03, 1, 0.93, wspace=0.0)
for ax, w, title in zip(axes, H_, ["Before: 2021/22–2022/23", "After: 2023/24–2024/25"]):
    ring(ax, H_[w], title)
present = {grp.get(n, "Untracked") for n in shown}
handles = [Line2D([], [], marker="o", ls="", color=c, ms=6, label={"Saudi": "Saudi Pro League"}.get(l, l + " clubs"))
           for l, c in style.GROUP_COLORS.items() if l in present]
handles.append(Line2D([], [], color=style.ORANGE, lw=2, label="Trade with a Saudi club"))
fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9, bbox_to_anchor=(0.5, 0.05), frameon=False,
           handletextpad=0.2, columnspacing=0.9)
style.save(fig, "fig_club_network")
ring_counts = pd.DataFrame([{"window": w, "clubs": len(shown), "links": H.number_of_edges(),
                             "saudi_links": sum(is_sa(u) or is_sa(v) for u, v in H.edges), "saudi_clubs": sum(map(is_sa, shown))}
                            for w, H in H_.items()])
ring_counts.to_csv(style.TAB / "club_network_figure.csv", index=False)
print(ring_counts, {b: len(v) for b, v in blocks.items()})
Image(str(style.FIG / "fig_club_network.png"))

# %% [markdown]
# ## 3. Report figure: basic properties and external validation
# Degree and strength distributions of two seasons (as in notebook 01) next to the FIFA comparison
# (table from notebook 05), so the report's Methodology can show both in one compact figure.

# %%
from networks import season_graphs, season_label

def ccdf(x):
    x = np.asarray(x, float); x = x[x > 0]
    u = np.unique(x)
    return u, np.array([(x >= v).mean() for v in u])

GM = {s: build_graph(df, [s], "movement", clubs, names) for s in (2016, 2023)}
GPd = {s: build_graph(df, [s], "paid", clubs, names) for s in (2016, 2023)}
val = pd.read_csv(style.TAB / "fifa_validation.csv", index_col=0)
r_fifa = np.corrcoef(val.dataset_intl_eur_bn, val.FIFA_usd_bn)[0, 1]

fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_WIDTH, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1.2]))
for ax, Gs, wt, xl, ttl in [(axes[0], GM, None, "Degree $k$ (in + out)", "(a) Degree, movement layer"),
                            (axes[1], GPd, "weight", "Strength $s$ (EUR)", "(b) Strength, paid layer")]:
    for s, c in [(2016, style.SEQ[2]), (2023, style.SEQ[5])]:
        xs, ys = ccdf([d for _, d in Gs[s].degree(weight=wt)])
        ax.loglog(xs, ys, lw=1.7, color=c, alpha=0.95, solid_capstyle="round", label=season_label(s))
    ax.set_xlabel(xl, fontsize=9.5); ax.set_title(ttl, fontsize=9.5)
    ax.tick_params(labelsize=9.5)
    ax.minorticks_off()                                   # only labelled decades, same in both panels
    ax.set_yticks([1, 1e-1, 1e-2, 1e-3]); ax.set_ylim(2e-4, 2)
axes[0].set_ylabel(r"$P(X \geq x)$", fontsize=9.5)
axes[0].legend(fontsize=9.5, handlelength=1.2, loc="lower left", frameon=False)
ax = axes[2]; yrs = list(val.index)
ax.plot(yrs, val.dataset_intl_eur_bn / val.dataset_intl_eur_bn.loc[2022] * 100, color=style.BLUE, marker="o",
        ms=3.5, label="This dataset (EUR)")
ax.plot(yrs, val.FIFA_usd_bn / val.FIFA_usd_bn.loc[2022] * 100, color=style.INK2, marker="s", ms=3.5, ls="--",
        label="FIFA (USD)")
ax.set_xticks(range(2019, 2026)); ax.set_xticklabels([str(y) if y in (2019, 2022, 2025) else "" for y in range(2019, 2026)])

ax.set_xlabel("Calendar year", fontsize=9.5); ax.set_ylabel("Index, 2022 = 100", fontsize=9.5)
ax.set_title(f"(c) Fees vs FIFA ($r$ = {r_fifa:.3f})", fontsize=9.5)
ax.tick_params(labelsize=9.5); ax.legend(fontsize=9.5, loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.1)
ax.set_ylim(55, 255)
fig.tight_layout(w_pad=0.8)
style.save(fig, "fig_basics")
Image(str(style.FIG / "fig_basics.png"))
