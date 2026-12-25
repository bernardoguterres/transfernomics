# %% [markdown]
# # 03 · Part B — The Ronaldo signal shock (Man Utd → Al-Nassr, free, 1 Jan 2023)
# **H2:** a structural shock. A new cluster of high-spending clubs appeared on the periphery and
# acted first as a **sink** (it buys players for fees but rarely sells them on), possibly turning into a **hub**.
#
# * B1 Timeline: when did the money arrive relative to Ronaldo (Jan 2023) and the PIF takeover (Jun 2023)?
# * B2 Hub or sink? Flows in/out, sink index, onward transfers, ages — vs comparator leagues
# * B3 Network position of the Saudi league (PageRank, betweenness, strength rank)
# * B4 Communities: do Saudi clubs form their own module or join Europe's?
# * B5 Who depends on Saudi money? Removal experiment vs strength-matched null
# * B6 (stretch) Is Saudi Arabia following China's 2016–17 path?

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from scipy.stats import binom
from infomap import Infomap
from sklearn.metrics import normalized_mutual_info_score as nmi
from IPython.display import Image
import style; style.apply()
from networks import (load_clean, build_graph, season_graphs, window_graphs, club_names, SEASONS, WINDOWS,
                      season_label, RONALDO_DATE, PIF_DATE)
from metrics import undirected_simple, group_flows, giant_component, avg_path_length
from clean import load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
COMP = {"Saudi Pro League": SAUDI,
        "Premier League": set(clubs[clubs.league == "GB1"].club_id),
        "Süper Lig": set(clubs[clubs.league == "TR1"].club_id),
        "MLS": set(clubs[clubs.league == "MLS1"].club_id)}
COMP_COLORS = {"Saudi Pro League": style.ORANGE, "Premier League": style.BLUE, "Süper Lig": style.AQUA, "MLS": style.DGREY}
COMP_MARKERS = {"Saudi Pro League": "o", "Premier League": "s", "Süper Lig": "^", "MLS": "D"}  # not by colour alone
players = load_raw()["players"][["player_id", "date_of_birth"]]
df = df.merge(players, on="player_id", how="left")
df["age"] = (df.date - pd.to_datetime(df.date_of_birth, errors="coerce")).dt.days / 365.25
print({k: len(v) for k, v in COMP.items()})

# %% [markdown]
# ## B1. Timeline of Saudi signings and spending

# %%
into = df[df.dst.isin(SAUDI) & ~df.src.isin(SAUDI)].copy()
into["month"] = into.date.dt.to_period("M")
mon = into.groupby("month").agg(moves=("player_id", "size"), fees=("fee", lambda s: s.fillna(0).sum() / 1e6))
mon = mon.reindex(pd.period_range("2021-06", "2026-06", freq="M"), fill_value=0)
mon.to_csv(style.TAB / "saudi_monthly_inflows.csv")
first_big = mon[mon.fees >= 100].index.min()
lag = (first_big - pd.Period(RONALDO_DATE, "M")).n
print(f"First month with ≥ €100m of Saudi inflows: {first_big} → {lag} months after Ronaldo, "
      f"{(first_big - pd.Period(PIF_DATE, 'M')).n} month(s) after the PIF takeover")
print("Jan 2023:", mon.loc["2023-01"].to_dict(), "| Jul–Aug 2023:", mon.loc["2023-07":"2023-08"].sum().round(1).to_dict())

# %%
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.8))
x = mon.index.to_timestamp()
ax.bar(x, mon.fees, width=25, color=style.ORANGE)
for d, lab, ha in [(RONALDO_DATE, "Ronaldo joins Al-Nassr ", "right"), (PIF_DATE, " PIF takes over 4 clubs", "left")]:
    ax.axvline(d, color=style.GREY, ls="--", lw=1)
    ax.text(d, 0.97, lab, transform=ax.get_xaxis_transform(), va="top", ha=ha, fontsize=8.5, color=style.INK2)
ax.set_ylim(0, mon.fees.max() * 1.22)  # headroom so the event labels sit above the bars
ax.set_ylabel("Fees paid by Saudi clubs\n(EUR m per month)")
style.save(fig, "fig_saudi_timeline")
Image(str(style.FIG / "fig_saudi_timeline.png"))

# %% [markdown]
# ### Was the money the PIF's? Spending by the four PIF-owned clubs
# The PIF took 75% of Al-Hilal, Al-Nassr, Al-Ittihad and Al-Ahli on 5 June 2023. If its capital is the
# mechanism, these four clubs should account for the jump. (They were already the biggest spenders, so
# the *level* change matters more than the share.)

# %%
PIF4 = {c for c in SAUDI if any(k in clubs.set_index("club_id").long_name.get(c, "") for k in
                                ["Al-Hilal", "Al-Nassr", "Al-Ittihad", "Al-Ahli"])}
assert len(PIF4) == 4, PIF4
sp = df[df.paid & df.dst.isin(SAUDI) & ~df.src.isin(SAUDI)]
pif = sp.groupby("season").apply(lambda x: pd.Series({"saudi_total_m": x.fee.sum() / 1e6,
                                                      "pif4_m": x[x.dst.isin(PIF4)].fee.sum() / 1e6}))
pif["pif4_share"] = pif.pif4_m / pif.saudi_total_m
pif = pif.loc[2019:2025]
pif.to_csv(style.TAB / "saudi_pif4_spending.csv")
pif.rename(index=season_label).round(2)

# %% [markdown]
# ### How much do clubs relegated before 2025 matter?
# The Saudi set is the 21 clubs currently listed for the Saudi Pro League. Saudi top-flight clubs relegated
# earlier are missing (Abha, Al-Tai, Al-Batin, Al-Adalah, Ohod; Al-Faisaly is left out because a Jordanian
# club shares the name). Their spending, compared with the Saudi set:

# %%
MISSING_NAMES = ["Abha", "Al-Tai", "Al-Batin", "Al-Adalah", "Ohod Club"]
MISSING = {c for c, n in names.items() if n in MISSING_NAMES} - SAUDI
dd = df[df.paid & df.season.between(2021, 2025)]
miss = pd.DataFrame({
    "missing_clubs_paid_m": dd[dd.dst.isin(MISSING) & ~dd.src.isin(SAUDI | MISSING)].groupby("season").fee.sum() / 1e6,
    "saudi_set_paid_m": dd[dd.dst.isin(SAUDI) & ~dd.src.isin(SAUDI)].groupby("season").fee.sum() / 1e6}).fillna(0)
miss["missing_share"] = miss.missing_clubs_paid_m / (miss.missing_clubs_paid_m + miss.saudi_set_paid_m)
miss.to_csv(style.TAB / "saudi_missing_clubs.csv")
print(sorted(names[c] for c in MISSING))
miss.rename(index=season_label).round(3)

# %% [markdown]
# ## B2. Hub or sink?
# Sink index = (in − out) / (in + out) of flows between the league and all clubs outside it:
# +1 = pure sink (only imports), 0 = balanced, −1 = pure exporter.

# %%
GP = season_graphs(df, "paid", clubs)
GM = season_graphs(df, "movement", clubs)
rows = []
for s in SEASONS:
    for lg, mem in COMP.items():
        fp, fm = group_flows(GP[s], mem), group_flows(GM[s], mem)
        rows.append({"season": s, "league": lg, "fees_in_m": fp["in_w"] / 1e6, "fees_out_m": fp["out_w"] / 1e6,
                     "sink_fees": fp["sink_index_w"], "moves_in": fm["in_n"], "moves_out": fm["out_n"],
                     "sink_moves": fm["sink_index_n"]})
flows = pd.DataFrame(rows)
flows.to_csv(style.TAB / "league_flows_sink_index.csv", index=False)
flows[flows.league == "Saudi Pro League"].assign(season=lambda d: d.season.map(season_label)).round(2)

# %% [markdown]
# ### Onward transfers and ages
# Of the players a league signs in season *s* (permanent, from outside the league), what share
# leave the league again (permanently) within 24 months? Cohorts 14/15–23/24 so every cohort has
# a full 24-month follow-up before the end of the data (July 2026).

# %%
def onward(mem, s):
    arr = df[df.dst.isin(mem) & ~df.src.isin(mem) & (df.season == s)]
    if arr.empty:
        return np.nan, 0, np.nan
    left = 0
    for _, r in arr.iterrows():
        nxt = df[(df.player_id == r.player_id) & (df.date > r.date) & (df.date <= r.date + pd.Timedelta(days=730))]
        left += bool((nxt.src.isin(mem) & ~nxt.dst.isin(mem)).any())
    return left / len(arr), len(arr), arr.age.median()

ow = []
for s in range(2014, 2024):
    for lg, mem in COMP.items():
        rate, n, age = onward(mem, s)
        ow.append({"season": s, "league": lg, "onward_24m": rate, "arrivals": n, "median_age_in": age})
ow = pd.DataFrame(ow)
ow.to_csv(style.TAB / "onward_transfer_rates.csv", index=False)
ow.pivot(index="season", columns="league", values="onward_24m").rename(index=season_label).round(2)

# %%
ages = []
for s in SEASONS:
    a_in = df[df.dst.isin(SAUDI) & ~df.src.isin(SAUDI) & (df.season == s)].age
    a_out = df[df.src.isin(SAUDI) & ~df.dst.isin(SAUDI) & (df.season == s)].age
    ages.append({"season": season_label(s), "median_age_in": a_in.median(), "median_age_out": a_out.median(),
                 "n_in": len(a_in), "n_out": len(a_out)})
ages = pd.DataFrame(ages).set_index("season"); ages.to_csv(style.TAB / "saudi_ages.csv")
ages.round(1)

# %% [markdown]
# ### Players versus money after 2023
# The sink index measures fees. Players also leave Saudi clubs, so here the two are separated: moves
# in and out of the Saudi league in 2023/24–2025/26 (permanent moves with clubs outside the league),
# how many departures carried a fee, and the fees in each direction.

# %%
POSTS = [2023, 2024, 2025]
p_in = df[df.dst.isin(SAUDI) & ~df.src.isin(SAUDI) & df.season.isin(POSTS)]
p_out = df[df.src.isin(SAUDI) & ~df.dst.isin(SAUDI) & df.season.isin(POSTS)]
pflows = pd.DataFrame([{
    "players_in": len(p_in), "players_out": len(p_out),
    "players_out_with_fee": int((p_out.fee > 0).sum()),
    "fees_in_eur_m": p_in.fee.sum() / 1e6, "fees_out_eur_m": p_out.fee.sum() / 1e6,
    "out_to_untracked": int((~p_out.dst.isin(set(clubs.club_id))).sum()),
}])
pflows.to_csv(style.TAB / "saudi_player_flows.csv", index=False)
pflows.round(1)

# %%
fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.5), sharey=False)
# Hide league-seasons with too little data to be meaningful (same rule for every league):
# fewer than EUR 5m of fees in+out (sink index) or fewer than 10 arrivals (onward rate).
for lg, c in COMP_COLORS.items():
    f = flows[flows.league == lg].copy()
    f.loc[f.fees_in_m + f.fees_out_m < 5, "sink_fees"] = np.nan
    lw, z = (2.4, 3) if lg == "Saudi Pro League" else (1.5, 2)
    axes[0].plot(f.season, f.sink_fees, color=c, lw=lw, zorder=z, marker=COMP_MARKERS[lg], ms=4, label=lg)
    o = ow[ow.league == lg].copy()
    o.loc[o.arrivals < 10, "onward_24m"] = np.nan
    axes[1].plot(o.season, o.onward_24m, color=c, lw=lw, zorder=z, marker=COMP_MARKERS[lg], ms=4, label=lg)
axes[0].axhline(0, color=style.INK2, lw=0.8)
axes[0].set_title("Sink index of fees\n(+1 = only buys, −1 = only sells)", fontsize=10)
axes[1].set_title("Arrivals leaving within 24 months\n(share of each season's arrivals)", fontsize=10)
for ax in axes:
    style.event_lines(ax, labels=False, color=style.INK2, lw=1.1, zorder=1.5)
    ax.set_xticks([2014, 2017, 2020, 2023]); ax.set_xticklabels(["14/15", "17/18", "20/21", "23/24"])
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09))
fig.tight_layout()
style.save(fig, "fig_saudi_sink")
Image(str(style.FIG / "fig_saudi_sink.png"))

# %% [markdown]
# ## B3. Network position of the Saudi league among leagues
# Every tracked league is contracted into a single node at the same time (untracked clubs stay as
# individual nodes), so leagues are compared with leagues on the same graph. Ranks among the ~40
# league nodes: spending (paid in-strength), PageRank on the movement graph (transfer counts),
# and betweenness on the undirected, unweighted projection of the paid graph.

# %%
LEAGUE_NAMES = {"SA1": "Saudi Pro League", "GB1": "Premier League", "TR1": "Süper Lig", "MLS1": "MLS"}

def league_graph(G):
    m = lambda n: f"L:{league[n]}" if n in league else n
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        a, b = m(u), m(v)
        if a == b:
            continue
        if H.has_edge(a, b):
            H[a][b]["weight"] += d["weight"]; H[a][b]["count"] += d["count"]
        else:
            H.add_edge(a, b, weight=d["weight"], count=d["count"])
    return H

pos = []
for s in SEASONS:
    H = league_graph(GP[s])
    L = [n for n in H if isinstance(n, str) and n.startswith("L:")]
    sin = pd.Series(dict(H.in_degree(weight="weight")))[L].rank(ascending=False)
    movement = league_graph(GM[s])
    movement_leagues = [n for n in movement if isinstance(n, str) and n.startswith("L:")]
    pr = pd.Series(nx.pagerank(movement, weight="weight"))[movement_leagues].rank(ascending=False)
    U = undirected_simple(H)
    bt = pd.Series(nx.betweenness_centrality(U, weight=None))[L].rank(ascending=False)
    # Betweenness rewards being the only link of a small club: count those clubs, and rank again among leagues only.
    only = pd.Series(nx.betweenness_centrality(U.subgraph(L), weight=None)).rank(ascending=False)
    for code, lg in LEAGUE_NAMES.items():
        k = f"L:{code}"
        if k in sin or k in pr:
            pos.append({"season": s, "league": lg, "n_leagues": len(L), "spending_rank": sin.get(k, np.nan),
                        "pagerank_rank": pr.get(k, np.nan), "betweenness_rank": bt.get(k, np.nan),
                        "betweenness_rank_leagues_only": only.get(k, np.nan),
                        "partners": U.degree(k) if k in U else np.nan,
                        "single_link_clubs": sum(U.degree(n) == 1 for n in U[k]) if k in U else np.nan})
pos = pd.DataFrame(pos)
pos.to_csv(style.TAB / "league_ranks.csv", index=False)
pos.pivot(index="season", columns="league", values=["spending_rank", "pagerank_rank", "betweenness_rank"]).rename(index=season_label)

# %%
fig, axes = plt.subplots(1, 2, figsize=(0.7 * style.TEXT_WIDTH, 2.3), sharey=True)
for ax, (k, t) in zip(axes, [("spending_rank", "Spending"), ("betweenness_rank", "Betweenness")]):
    for lg, c in COMP_COLORS.items():
        p = pos[pos.league == lg]
        lw, z = (2.4, 3) if lg == "Saudi Pro League" else (1.5, 2)
        ax.plot(p.season, p[k], color=c, lw=lw, zorder=z, marker=COMP_MARKERS[lg], ms=4, label=lg)
    ax.set_title(t, fontsize=10)
    style.event_lines(ax, labels=False, color=style.INK2, lw=1.1, zorder=1.5)
    ax.set_xticks([2014, 2019, 2024]); ax.set_xticklabels(["14/15", "19/20", "24/25"])
for x, lab in [(2017, "Neymar"), (2022.5, "Ronaldo")]:
    axes[0].text(x - 0.15, 0.015, lab, transform=axes[0].get_xaxis_transform(), rotation=90, ha="right",
                 va="bottom", fontsize=9, color=style.INK2)
axes[0].invert_yaxis()
axes[0].set_yticks([1, 5, 10, 15, 20, 25, 30])
axes[0].set_ylabel("Rank among tracked\nleagues (1 = highest)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17), columnspacing=1.2, labelspacing=0.25)
fig.tight_layout()
style.save(fig, "fig_league_ranks")
Image(str(style.FIG / "fig_league_ranks.png"))

# %% [markdown]
# ## B4. Communities: does the Saudi league form its own module, or join Europe's?
# Infomap (directed, weighted by number of moves — a flow-based method, so sinks are visible) and
# Louvain (undirected) on each window of the movement layer.

# %%
WG = window_graphs(df, "movement", clubs)

def infomap_partition(G, seed=1):
    im = Infomap(f"--directed --two-level --silent --seed {seed} --num-trials 10")
    idx = {n: i for i, n in enumerate(G.nodes)}
    for u, v, d in G.edges(data=True):
        im.add_link(idx[u], idx[v], d["weight"])
    im.run()
    inv = {i: n for n, i in idx.items()}
    return {inv[node.node_id]: node.module_id for node in im.nodes}, im.codelength

def module_profile(part, members):
    """Where do the Saudi clubs sit? Share of Saudi clubs in the largest Saudi module and that
    module's composition by league."""
    sm = pd.Series({n: m for n, m in part.items() if n in members})
    if sm.empty:
        return {}
    top_mod = sm.value_counts().index[0]
    mem = [n for n, m in part.items() if m == top_mod]
    comp = pd.Series([league.get(n, "untracked") for n in mem]).value_counts(normalize=True)
    return {"saudi_in_main_module": sm.value_counts(normalize=True).iloc[0],
            "n_saudi_modules": sm.nunique(), "module_size": len(mem),
            "module_share_saudi": comp.get("SA1", 0),
            "module_top_other_leagues": ", ".join(f"{k} {v:.0%}" for k, v in comp.drop("SA1", errors="ignore").head(3).items())}

com_rows, parts = [], {}
for w, g in WG.items():
    part, L = infomap_partition(g)
    parts[w] = part
    lv = nx.community.louvain_communities(undirected_simple(g), weight="weight", seed=1)
    lpart = {n: i for i, c in enumerate(lv) for n in c}
    U = undirected_simple(g)
    com_rows.append({"window": w, "infomap_modules": len(set(part.values())), "codelength": L,
                     "louvain_modularity": nx.community.modularity(U, lv, weight="weight"),
                     **{f"im_{k}": v for k, v in module_profile(part, SAUDI).items()},
                     **{f"lv_{k}": v for k, v in module_profile(lpart, SAUDI).items()}})
com = pd.DataFrame(com_rows).set_index("window")
com.to_csv(style.TAB / "saudi_communities.csv")
com.T

# %%
# Seed stability: Infomap is stochastic, so repeat the Saudi-module measure with five seeds per window.
seed_rows = []
for w, g in WG.items():
    for sd in [1, 2, 3, 4, 5]:
        pt, _ = infomap_partition(g, seed=sd)
        sm = pd.Series({n: m for n, m in pt.items() if n in SAUDI})
        seed_rows.append({"window": w, "seed": sd, "saudi_in_main_module": sm.value_counts(normalize=True).iloc[0]})
im_seeds = pd.DataFrame(seed_rows)
im_seeds.to_csv(style.TAB / "infomap_seed_stability.csv", index=False)
im_seeds.pivot(index="seed", columns="window", values="saudi_in_main_module").round(2)

# %%
# Louvain seed stability for the post-2023 window: do Saudi clubs share one community, and with whom?
lv_rows = []
U_post = undirected_simple(WG["ronaldo_post"])
for sd in [1, 2, 3, 4, 5]:
    comms = nx.community.louvain_communities(U_post, weight="weight", seed=sd)
    lp = {n: i for i, c in enumerate(comms) for n in c}
    sm = pd.Series({n: lp[n] for n in SAUDI if n in lp})
    top = sm.value_counts().index[0]
    mem = [n for n, m in lp.items() if m == top]
    comp = pd.Series([league.get(n, "untracked") for n in mem]).value_counts(normalize=True)
    lv_rows.append({"seed": sd, "saudi_in_main_community": sm.value_counts(normalize=True).iloc[0],
                    "community_size": len(mem), "share_premier_league": comp.get("GB1", 0), "share_serie_a": comp.get("IT1", 0)})
lv_seeds = pd.DataFrame(lv_rows).set_index("seed")
lv_seeds.to_csv(style.TAB / "louvain_seed_stability.csv")
lv_seeds.round(2)

# %% [markdown]
# **Reading.** Most Saudi clubs already shared one Infomap flow module before 2023 (75%), and all of them do
# after it: the closed basin mostly predates the Saudi entry, because Saudi clubs mostly trade with
# each other. What changed after 2023 is the volume flowing into it. Louvain always groups the Saudi clubs
# together, but the other members of their community change with the seed, so no conclusion is drawn
# about which European clubs belong to it.

# %%
# Stability of the overall partition between consecutive windows (NMI on common clubs)
ws = list(WINDOWS)
stab = []
for a, b in zip(ws[:-1], ws[1:]):
    common = sorted(set(parts[a]) & set(parts[b]))
    stab.append({"from": a, "to": b, "common_clubs": len(common),
                 "nmi": nmi([parts[a][n] for n in common], [parts[b][n] for n in common])})
pd.DataFrame(stab).round(3)

# %% [markdown]
# ## B5. Who depends on Saudi money?
# In the post-Ronaldo seasons (23/24–25/26), what share of each league's transfer income came from
# Saudi clubs, and what happens to the paid network if the Saudi clubs are removed — compared with
# removing 21 random clubs matched on strength?

# %%
post = build_graph(df, [2023, 2024, 2025], "paid", clubs, names)
inc = []
for u, v, d in post.edges(data=True):
    if u in SAUDI:
        continue
    inc.append({"seller": u, "league": league.get(u, "untracked"), "fee": d["weight"], "from_saudi": v in SAUDI})
inc = pd.DataFrame(inc)
by_league = inc.groupby("league").apply(lambda g: pd.Series({
    "income_m": g.fee.sum() / 1e6, "from_saudi_m": g[g.from_saudi].fee.sum() / 1e6}))
by_league["saudi_share"] = by_league.from_saudi_m / by_league.income_m
by_league = by_league[by_league.income_m > 50].sort_values("from_saudi_m", ascending=False, kind="stable")
by_league.to_csv(style.TAB / "saudi_dependency_by_league.csv")
by_club = inc.groupby("seller").apply(lambda g: pd.Series({
    "income_m": g.fee.sum() / 1e6, "from_saudi_m": g[g.from_saudi].fee.sum() / 1e6}))
by_club["saudi_share"] = by_club.from_saudi_m / by_club.income_m
by_club.index = by_club.index.map(names)
by_club.sort_values("from_saudi_m", ascending=False).head(15).round(2).to_csv(style.TAB / "saudi_dependency_top_clubs.csv")
print(f"Saudi clubs paid €{inc[inc.from_saudi].fee.sum() / 1e9:.2f}bn = {inc[inc.from_saudi].fee.sum() / inc.fee.sum():.1%} "
      "of all transfer income of non-Saudi clubs in 23/24–25/26")
pd.Series({"saudi_paid_bn": inc[inc.from_saudi].fee.sum() / 1e9,
           "share_of_non_saudi_income": inc[inc.from_saudi].fee.sum() / inc.fee.sum(),
           "first_big_month": str(first_big), "lag_months_after_ronaldo": lag,
           "jan2023_fees_m": mon.loc["2023-01", "fees"], "jan2023_moves": mon.loc["2023-01", "moves"],
           "julaug2023_fees_m": mon.loc["2023-07":"2023-08", "fees"].sum(),
           "julaug2023_moves": mon.loc["2023-07":"2023-08", "moves"].sum()}).to_csv(style.TAB / "saudi_summary.csv")
display(by_league.head(10).round(2))
by_club.sort_values("from_saudi_m", ascending=False).head(12).round(2)

# %%
def structure(G):
    U = undirected_simple(G)
    GC = giant_component(U)
    return {"giant_frac": GC.number_of_nodes() / U.number_of_nodes(), "avg_path": avg_path_length(U, 300),
            "total_fees_bn": U.size(weight="weight") / 1e9}

base_s = structure(post)
removed = post.copy(); removed.remove_nodes_from(SAUDI & set(post))
obs_s = structure(removed)
strength = pd.Series(dict(post.degree(weight="weight")))
non_saudi = strength.drop(list(SAUDI & set(post)))
bins = pd.qcut(non_saudi.rank(method="first"), 20, labels=False)
saudi_clubs = sorted(SAUDI & set(post))
saudi_bins = pd.Series([
    int(min(19, (non_saudi < strength[c]).mean() * 20)) for c in saudi_clubs
]).value_counts().sort_index()
candidates = {b: non_saudi.index[bins == b].to_numpy() for b in saudi_bins.index}
rng = np.random.default_rng(3)
null_s = []
for i in range(200):
    pick = np.concatenate([
        rng.choice(candidates[b], size=n, replace=False) for b, n in saudi_bins.items()
    ])
    assert len(set(pick)) == len(saudi_clubs)
    H = post.copy(); H.remove_nodes_from(pick)
    null_s.append(structure(H))
null_s = pd.DataFrame(null_s)
rem = pd.DataFrame({"intact": base_s, "Saudi removed": obs_s, "null mean (matched)": null_s.mean(),
                    "null sd": null_s.std()})
rem["z"] = (rem["Saudi removed"] - rem["null mean (matched)"]) / rem["null sd"]
rem["null 2.5%"] = null_s.quantile(0.025)
rem["null 97.5%"] = null_s.quantile(0.975)
rem["clubs removed"] = len(saudi_clubs)
rem["null draws"] = len(null_s)
rem.to_csv(style.TAB / "saudi_removal.csv")
rem.round(3)

# %% [markdown]
# ## B6 (stretch). Is Saudi Arabia following China's path?
# The Chinese Super League's 2016–17 spending boom faded after a 2017 transfer tax and salary caps.
# China's league is not tracked in the dataset, so only flows to/from tracked clubs are observed;
# for a fair comparison the Saudi flows below are restricted in the same way.

# %%
CHINA_NAMES = ["JS Suning", "BJ Guoan", "SH Port", "GZ Evergrande", "DL Pro", "TJ Tianhai", "HB CFFC", "SH Shenhua",
               "CQ Dangdai Lif.", "CC Yatai", "TJ Jinmen Tiger", "HN FC", "WH Yangtze", "SZ FC", "GZ Hengfeng"]
CHINA = {c for c, n in names.items() if n in CHINA_NAMES}
tracked = set(clubs.club_id)
def boom(mem, years, label):
    out = []
    for i, s in enumerate(years):
        d = df[df.paid & (df.season == s)]
        fin = d[d.dst.isin(mem) & d.src.isin(tracked - mem)].fee.sum() / 1e6
        fout = d[d.src.isin(mem) & d.dst.isin(tracked - mem)].fee.sum() / 1e6
        out.append({"league": label, "year_rel": i, "season": season_label(s), "fees_in_m": fin, "fees_out_m": fout,
                    "sink_index": (fin - fout) / (fin + fout) if fin + fout else np.nan})
    return out
cmp_boom = pd.DataFrame(boom(CHINA, range(2014, 2020), "China (boom 15/16–16/17)") +
                        boom(SAUDI, range(2021, 2026), "Saudi (boom 23/24–)"))
cmp_boom.to_csv(style.TAB / "china_vs_saudi.csv", index=False)
print(len(CHINA), "Chinese clubs identified")
cmp_boom.round(2)

# %% [markdown]
# ## B7. New and persistent Saudi trading links on a fixed set of clubs
# Restrict both endpoints to clubs observed in every movement snapshot from 2021/22 to 2025/26.
# A new tie is a directed link not observed in an earlier season of this five-season window.

# %%
tie_years = list(range(2021, 2026))
fixed_clubs = set.intersection(*(set(GM[s]) for s in tie_years))
saudi_fixed = SAUDI & fixed_clubs
ties = {
    s: {(u, v) for u, v in GM[s].edges if u in fixed_clubs and v in fixed_clubs
        and (u in saudi_fixed) != (v in saudi_fixed)}
    for s in tie_years
}
seen = set()
turnover = []
for s in tie_years:
    current = ties[s]
    new = current - seen
    following = ties.get(s + 1)
    turnover.append({
        "season": season_label(s), "fixed_clubs": len(fixed_clubs),
        "fixed_saudi_clubs": len(saudi_fixed), "ties": len(current),
        "new": len(new) if s > tie_years[0] else None,
        "repeat": len(current & seen) if s > tie_years[0] else None,
        "new_present_next": len(new & following) if following is not None and s > tie_years[0] else None,
        "all_present_next": len(current & following) if following is not None else None,
    })
    seen.update(current)

# How unusual is it that a new link does not recur? The same count for new links between two non-Saudi
# clubs of the same fixed set that play in different leagues (untracked clubs count as one league each).
lg_of = lambda n: league.get(n, n)
other = {s: {(u, v) for u, v in GM[s].edges if u in fixed_clubs and v in fixed_clubs and u not in SAUDI
             and v not in SAUDI and lg_of(u) != lg_of(v)} for s in tie_years}
seen_o = set()
for row, s in zip(turnover, tie_years):
    new = other[s] - seen_o
    if s > tie_years[0] and s + 1 in other:
        k = len(new & other[s + 1])
        row["other_new"], row["other_new_present_next"] = len(new), k
        row["p_at_most"] = binom.cdf(row["new_present_next"], row["new"], k / len(new))
    seen_o.update(other[s])
pd.DataFrame(turnover).to_csv(style.TAB / "saudi_tie_turnover.csv", index=False)
