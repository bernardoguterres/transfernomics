# %% [markdown]
# # 10 · Removal simulation: removing the highest-degree clubs
# A computer simulation from the module's list of research methods: clubs are removed one at a time,
# highest degree (most trading partners) first, and we track the share of clubs left in the largest
# connected group (`src/attack.py`). The same is done in random order (random failure).
#
# * **Robustness** R = (1/N) sum_q s(q): the area under the curve of the giant-component share s
#   against the number of clubs removed, between 1/N and 1/2 (lower = falls apart sooner).
# * **Null model (link-pair rewiring).** Every club keeps its degree, so the attack removes clubs in
#   the same order of degree; only who is linked to whom changes. z = (R - <R_null>) / sd over 50
#   rewired networks says whether the wiring makes the network more (z > 0) or less (z < 0) robust to
#   losing its hubs than its degrees alone would.
# * **Did an event change it?** Steps at each event are ranked against the nine candidate dates and
#   tested as in notebooks 05 and 09 (size >= 5%, rank <= 2, and rank <= 2 on the tracked-only
#   network and the balanced panel), with and without Saudi clubs.
#
# All on the undirected paid layer, one network per season; degrees are computed once at the start
# and ties broken at random (10 tie-breaks per attack).

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx
import matplotlib.pyplot as plt
import style; style.apply()
from networks import balanced_panel, load_clean, season_graphs, SEASONS, season_label
from metrics import undirected_simple
from nulls import rewire_undirected
from attack import attack, failure, robustness

df, clubs = load_clean()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
TRACKED = set(clubs.club_id)
paid = df[df.paid]
BALANCED = balanced_panel(df)
NETS = {"baseline": None, "tracked": TRACKED, "balanced": BALANCED}
N_NULL, TOP = 50, 0.05
CANDS = list(range(2016, 2025))
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}


def graphs(keep=None, drop=frozenset()):
    d = df if keep is None else df[df.src.isin(keep) & df.dst.isin(keep)]
    d = d[~(d.src.isin(drop) | d.dst.isin(drop))]
    return {s: nx.Graph(undirected_simple(g).edges()) for s, g in season_graphs(d, "paid", clubs).items()}


def measure(U):
    a, f = attack(U), failure(U)
    n = U.number_of_nodes()
    k = int(round(TOP * n))
    nul = np.array([robustness(attack(nx.Graph(rewire_undirected(U, seed=i).edges()), seeds=range(3)))
                    for i in range(N_NULL)])
    k5 = int(round(0.2 * n))
    deg = pd.Series(dict(U.degree()))
    rank = deg.rank(ascending=False, method="min")  # 1 = most partners
    sa = [c for c in U.nodes if c in SAUDI]
    return {"clubs": n, "R_attack": robustness(a), "R_failure": robustness(f), "giant0": a[0],
            "giant_attack_top": a[k], "giant_failure_top": f[k],
            "giant_attack_fifth": a[k5], "giant_failure_fifth": f[k5], "null_mean": nul.mean(),
            "null_sd": nul.std(ddof=1), "z_R": (robustness(a) - nul.mean()) / nul.std(ddof=1),
            "saudi_in_top": int((rank[sa] <= k).sum()) if sa else 0, "top_k": k,
            "saudi_best_rank": rank[sa].min() if sa else np.nan}


# %% [markdown]
# ## 1. Season series

# %%
rows, curves = [], {}
VARIANTS = {"baseline": dict(), "tracked": dict(keep=TRACKED), "balanced": dict(keep=BALANCED),
            "baseline_nosa": dict(drop=SAUDI)}
for var, kw in VARIANTS.items():
    for s, U in graphs(**kw).items():
        rows.append({"variant": var, "season": s, **measure(U)})
        if var == "baseline":
            curves[s] = (attack(U), failure(U))
    print(var, "done")
at = pd.DataFrame(rows)
at.to_csv(style.TAB / "attack_seasons.csv", index=False)
at[at.variant == "baseline"].set_index("season").round(3)

# %% [markdown]
# ## 2. Step at each event, ranked against the nine dates

# %%
def steps(y):
    return pd.Series({c: y.loc[[c, c + 1]].mean() - y.loc[[c - 2, c - 1]].mean() for c in CANDS})


def rank_of(d, t):
    return int((d.abs() >= abs(d[t])).sum())


at["R_x"] = at.R_attack - at.null_mean     # the excess over rewired networks, the unit the report compares
out = []
for metric in ["R_x", "z_R", "R_attack"]:
    st = {v: steps(at[at.variant == v].set_index("season")[metric]) for v in VARIANTS}
    for var in ["baseline", "baseline_nosa"]:
        raw = at[at.variant == var].set_index("season")["R_attack"]
        for ev, t in EVENTS.items():
            before = raw.loc[[t - 2, t - 1]].mean()
            pct = (st[var][t] if metric == "R_x" else raw.loc[[t, t + 1]].mean() - before) / before
            r = {"metric": metric, "variant": var, "event": ev, "delta": st[var][t],
                 "rank": rank_of(st[var], t), "pct_change_R": pct}
            if var == "baseline":
                r["rank_tracked"] = rank_of(st["tracked"], t)
                r["rank_balanced"] = rank_of(st["balanced"], t)
                r["significant"] = bool(abs(pct) >= 0.05 and r["rank"] <= 2 and
                                        r["rank_tracked"] <= 2 and r["rank_balanced"] <= 2)
            out.append(r)
        for c in CANDS:
            out.append({"metric": metric, "variant": var, "event": f"date_{c}", "delta": st[var][c],
                        "rank": rank_of(st[var], c)})
stp = pd.DataFrame(out)
stp.to_csv(style.TAB / "attack_steps.csv", index=False)
stp[stp.event.isin(EVENTS)].round(3)

# %% [markdown]
# ## 3. Figure

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
from matplotlib.lines import Line2D
for s, col in [(2022, style.GREY), (2023, style.BLUE)]:
    a, f = curves[s]
    q = np.arange(len(a)) / (len(a) - 1)
    a1.plot(q, a, color=col, lw=1.4)
    a1.plot(q, f, color=col, lw=1.4, ls="--")
a1.text(0.205, 0.33, "Highest degree\nfirst", fontsize=8.5, color=style.INK2, va="center")
a1.text(0.24, 0.66, "Random order", fontsize=8.5, color=style.INK2, va="bottom")
a1.set_xlim(0, 0.4); a1.set_ylim(0, 1)
a1.set_xlabel("Share of clubs removed"); a1.set_ylabel("Share of clubs in main group")
a1.legend(handles=[Line2D([], [], color=style.GREY, lw=1.4, label="22/23"),
                   Line2D([], [], color=style.BLUE, lw=1.4, label="23/24")],
          fontsize=8.5, loc="upper right", handlelength=1.8, borderaxespad=0.2)
a1.set_title("(a) Removing clubs", loc="left")
b = at[at.variant == "baseline"].set_index("season")
ns = at[at.variant == "baseline_nosa"].set_index("season")
a2.axhline(0, color=style.INK2, lw=0.8)
a2.plot(b.index, b.z_R, color=style.BLUE, marker="o", ms=3.5, lw=1.4, label="All clubs")
a2.plot(ns.index, ns.z_R, color=style.BLUE, lw=1.2, ls="--", label="Saudi clubs removed")
style.event_lines(a2, labels=False)
a2.set_xticks([2014, 2017, 2020, 2023])
a2.set_xticklabels(["14/15", "17/18", "20/21", "23/24"])
a2.set_xlim(2013.6, 2025.4)
a2.set_ylabel("Robustness to attack $z$\nvs rewired networks")
a2.legend(fontsize=8.5, loc="upper left", handlelength=1.8, borderaxespad=0.2)
a2.set_ylim(-3.2, 6.2)
a2.set_title("(b) Robustness by season", loc="left")
fig.tight_layout(w_pad=1.5)
style.save(fig, "fig_attack")
