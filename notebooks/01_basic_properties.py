# %% [markdown]
# # 01 · Basic network properties
# Per-season properties of the two layers (paid, movement), each compared against
# degree-preserving randomisations (directed Maslov–Sneppen rewiring, 200 per season).

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt, powerlaw
import style; style.apply()
from networks import load_clean, season_graphs, SEASONS, season_label
from metrics import basic_properties, undirected_simple
from nulls import rewire_directed, zscore

df, clubs = load_clean()
G = {"paid": season_graphs(df, "paid", clubs), "movement": season_graphs(df, "movement", clubs)}
N_NULL = 200

# %% [markdown]
# ## 1. Properties per season, with null-model z-scores

# %%
def null_stats(g, n=N_NULL):
    out = {"clustering": [], "assortativity": [], "reciprocity": []}
    for i in range(n):
        h = rewire_directed(g, seed=i)
        u = undirected_simple(h)
        out["clustering"].append(nx.average_clustering(u))
        out["assortativity"].append(nx.degree_assortativity_coefficient(u))
        out["reciprocity"].append(nx.reciprocity(h))
    return {k: np.array(v) for k, v in out.items()}

rows = []
for layer, gs in G.items():
    for s, g in gs.items():
        p = basic_properties(g)
        nul = null_stats(g)
        for k, v in nul.items():
            p[f"{k}_null"] = v.mean()
            p[f"{k}_z"] = zscore(p[k], v)
        rows.append({"layer": layer, "season": s, **p})
props = pd.DataFrame(rows)
props.to_csv(style.TAB / "basic_properties.csv", index=False)
show = props.assign(season=props.season.map(season_label)).set_index(["layer", "season"])
show[["N", "L", "density", "mean_degree", "giant_frac", "avg_path", "clustering", "clustering_z",
      "assortativity", "assortativity_z", "reciprocity", "reciprocity_z"]].round(3)

# %% [markdown]
# ## 2. Degree and strength distributions (CCDF) with power-law vs lognormal fits

# %%
def ccdf(x):
    """P(X >= x) at each unique positive value."""
    x = np.asarray(x, float); x = x[x > 0]
    u = np.unique(x)
    return u, np.array([(x >= v).mean() for v in u])

fits = []
fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.9))
for ax, (layer, wt, xlabel) in zip(axes, [("movement", None, "Degree k (in + out, movement layer)"),
                                           ("paid", "weight", "Strength s (EUR, paid layer, in + out)")]):
    for s, c in [(2016, style.SEQ[2]), (2023, style.SEQ[5])]:
        g = G[layer][s]
        x = np.array([d for _, d in g.degree(weight=wt)])
        xs, ys = ccdf(x)
        ax.loglog(xs, ys, color=c, lw=0, marker="o", ms=3, alpha=0.8, label=season_label(s))
        f = powerlaw.Fit(x[x > 0], discrete=wt is None, verbose=False)
        R, pval = f.distribution_compare("power_law", "lognormal", normalized_ratio=True)
        fits.append({"layer": layer, "season": season_label(s), "alpha": f.power_law.alpha,
                     "xmin": f.power_law.xmin, "n_tail": int((x >= f.power_law.xmin).sum()),
                     "R_pl_vs_ln": R, "p": pval})
    ax.set_xlabel(xlabel); ax.set_ylabel("P(X ≥ x)")
    ax.legend(title="Season", loc="lower left")
style.save(fig, "fig_degree_ccdf")
fits = pd.DataFrame(fits); fits.to_csv(style.TAB / "powerlaw_fits.csv", index=False)
fits.round(3)

# %%
from IPython.display import Image; Image(str(style.FIG / "fig_degree_ccdf.png"))

# %% [markdown]
# ## 3. Structural properties over time (observed vs null)

# %%
fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_WIDTH, 2.6), sharex=True)
for ax, k, title in zip(axes, ["reciprocity", "clustering", "assortativity"],
                        ["Reciprocity", "Clustering", "Degree assortativity"]):
    for layer, c in [("movement", style.BLUE), ("paid", style.AQUA)]:
        p = props[props.layer == layer]
        ax.plot(p.season, p[k], color=c, marker="o", ms=3, label=layer)
        ax.plot(p.season, p[f"{k}_null"], color=c, ls=":", lw=1.5)
    style.event_lines(ax, labels=False)
    ax.set_title(title)
    ax.set_xticks([2014, 2018, 2022, 2025]); ax.set_xticklabels(["14/15", "18/19", "22/23", "25/26"])
axes[0].legend(loc="upper left", fontsize=8.5)
fig.text(0.5, -0.04, "Solid: observed network · dotted: mean of 200 degree-preserving randomisations · dashed grey: Neymar / Ronaldo",
         ha="center", fontsize=8.5, color=style.INK2)
fig.tight_layout()
style.save(fig, "fig_structure_over_time")
Image(str(style.FIG / "fig_structure_over_time.png"))

# %% [markdown]
# ## 4. Is the post-2023 fall in movement-layer assortativity real?
# Two candidate explanations: (a) a Saudi effect, (b) the coverage artefact (fewer untracked,
# peripheral clubs recorded in recent seasons). Test: remove Saudi clubs; restrict to the
# fixed set of tracked clubs.

# %%
from networks import build_graph
sa = set(clubs[clubs.league == "SA1"].club_id); tracked = set(clubs.club_id)
rows = []
for s in SEASONS:
    u = undirected_simple(G["movement"][s])
    rows.append({"season": season_label(s),
                 "all clubs": nx.degree_assortativity_coefficient(u),
                 "without Saudi clubs": nx.degree_assortativity_coefficient(u.subgraph([n for n in u if n not in sa])),
                 "tracked clubs only": nx.degree_assortativity_coefficient(u.subgraph([n for n in u if n in tracked])),
                 "untracked nodes": sum(n not in tracked for n in u)})
chk = pd.DataFrame(rows).set_index("season"); chk.to_csv(style.TAB / "assortativity_check.csv")
chk.round(3)

# %% [markdown]
# Removing Saudi clubs changes nothing, while the tracked-only network is stable: the fall is a
# coverage artefact (peripheral untracked clubs drop out of recent seasons). Topological
# comparisons are therefore always repeated on the tracked-only network (notebook 05).
