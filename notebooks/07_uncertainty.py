# %% [markdown]
# # 07 · Uncertainty and further sensitivity checks
# 1. Bootstrap confidence intervals (transfers resampled with replacement within each season) for the
#    Saudi headline numbers: sink index, spending / PageRank / betweenness rank among leagues, 2023/24.
# 2. Bootstrap CI for the 24-month onward-transfer rate of the 2023/24 cohorts.
# 3. Cascade sensitivity: spending window, lead time and minimum packet size, each with its own baseline.
# 4. Fake-date placebo for the Neymar distance difference-in-differences.
# 5. Stability of null-model z-scores to the random seeds.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx
import statsmodels.formula.api as smf
import style; style.apply()
from networks import load_clean, build_graph, club_names, season_label
from metrics import undirected_simple, group_flows
from nulls import rewire_undirected, zscore
from cascade import benchmark_sales, trace, summarise
from clean import SNAPSHOT, load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
paid = df[df.paid].copy()
B = 300  # bootstrap replicates

# %% [markdown]
# ## 1. Bootstrap: Saudi position in 2023/24

# %%
def league_graph(G):
    m = lambda n: f"L:{league[n]}" if n in league else n
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        a, b = m(u), m(v)
        if a == b:
            continue
        w = d["weight"]
        if H.has_edge(a, b):
            H[a][b]["weight"] += w
        else:
            H.add_edge(a, b, weight=w)
    return H

def saudi_stats(rows):
    G = build_graph(rows, None, "paid", clubs, names)
    H = league_graph(G)
    L = [n for n in H if isinstance(n, str) and n.startswith("L:")]
    rank = lambda s: s[L].rank(ascending=False).get("L:SA1", np.nan)
    return {"sink_index": group_flows(G, SAUDI)["sink_index_w"],
            "spending_rank": rank(pd.Series(dict(H.in_degree(weight="weight")))),
            "pagerank_fee_rank": rank(pd.Series(nx.pagerank(H, weight="weight"))),  # paid layer, fee-weighted (accumulates at buyers)
            "betweenness_rank": rank(pd.Series(nx.betweenness_centrality(undirected_simple(H), weight=None)))}

rows = {}
for s in [2022, 2023, 2024, 2025]:
    base = paid[paid.season == s]
    est = saudi_stats(base)
    rng = np.random.default_rng(s)
    boot = pd.DataFrame([saudi_stats(base.sample(len(base), replace=True, random_state=int(rng.integers(1e9))))
                         for _ in range(B)])
    for k, v in est.items():
        rows[(season_label(s), k)] = {"estimate": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
boot_tab = pd.DataFrame(rows).T
boot_tab.index.names = ["season", "metric"]
boot_tab.to_csv(style.TAB / "bootstrap_saudi.csv")
boot_tab.round(3)

# %% [markdown]
# ## 2. Bootstrap: onward-transfer rate of the 2023/24 arrivals

# %%
COMP = {"Saudi Pro League": SAUDI, "Premier League": set(clubs[clubs.league == "GB1"].club_id),
        "Süper Lig": set(clubs[clubs.league == "TR1"].club_id), "MLS": set(clubs[clubs.league == "MLS1"].club_id)}
ow = []
for lg, mem in COMP.items():
    arr = df[df.dst.isin(mem) & ~df.src.isin(mem) & (df.season == 2023)]
    left = []
    for _, r in arr.iterrows():
        nxt = df[(df.player_id == r.player_id) & (df.date > r.date) & (df.date <= r.date + pd.Timedelta(days=730))]
        left.append(bool((nxt.src.isin(mem) & ~nxt.dst.isin(mem)).any()))
    left = np.array(left)
    rng = np.random.default_rng(1)
    bs = [rng.choice(left, len(left), replace=True).mean() for _ in range(2000)]
    ow.append({"league": lg, "arrivals": len(left), "onward_24m": left.mean(),
               "ci_low": np.quantile(bs, 0.025), "ci_high": np.quantile(bs, 0.975)})
ow = pd.DataFrame(ow).set_index("league")
ow.to_csv(style.TAB / "bootstrap_onward.csv")
ow.round(3)

# %% [markdown]
# ## 3. Cascade sensitivity
# Each configuration recomputes Neymar's cascade *and* the baseline of the 10 largest sales per season,
# so the percentile is always relative to the same rule.

# %%
seed = paid[(paid.player_name == "Neymar") & (paid.season == 2017)].iloc[0]
seeds = benchmark_sales(paid, SNAPSHOT)
configs = {"baseline (12 m window, no lead, ≥ €1m)": {},
           "6-month window": {"window_days": 182}, "18-month window": {"window_days": 548},
           "30-day lead allowed": {"lead_days": 30}, "packets ≥ €0.5m": {"min_amount": 5e5},
           "packets ≥ €2m": {"min_amount": 2e6}, "no minimum packet": {"min_amount": 0}}
cs = []
for name, kw in configs.items():
    base = []
    for i, r in seeds.iterrows():
        base.append({"seed_index": i, "season": r.season, "fee": r.fee,
                     **summarise(trace(paid, int(r.src), int(r.dst), r.fee, r.date, seed_index=i, **kw))})
    base = pd.DataFrame(base)
    is_focal = base.seed_index.eq(seed.name)
    fit = smf.ols("np.log1p(clubs_reached) ~ np.log(fee) + season", data=base.loc[~is_focal]).fit()
    base["res"] = np.log1p(base.clubs_reached) - fit.predict(base)
    fit = smf.ols("np.log1p(recirculated / 1e6) ~ np.log(fee) + season", data=base.loc[~is_focal]).fit()
    base["res_money"] = np.log1p(base.recirculated / 1e6) - fit.predict(base)
    n = base.loc[is_focal].iloc[0]
    cs.append({"configuration": name, "clubs_reached": n.clubs_reached, "multiplier": n.multiplier,
               "percentile_reach": (base.loc[~is_focal, "res"] < n.res).mean(), "percentile_money": (base.loc[~is_focal, "res_money"] < n.res_money).mean(),
               "rank_raw_reach": int((base.clubs_reached > n.clubs_reached).sum() + 1)})
cs = pd.DataFrame(cs).set_index("configuration")
cs.to_csv(style.TAB / "cascade_sensitivity.csv")
cs.round(3)

# %% [markdown]
# ## 4. Fake-date placebo for the Neymar distance DiD
# The same design with the "shock" placed at seasons where nothing comparable happened. With
# seeds PSG/Barcelona and distances from the two seasons before each date.

# %%
players = load_raw()["players"][["player_id", "date_of_birth", "position"]]
reg = paid[(paid.mv > 0)].merge(players, on="player_id", how="left")
reg["age"] = (reg.date - pd.to_datetime(reg.date_of_birth, errors="coerce")).dt.days / 365.25
reg["log_premium"] = np.log(reg.fee / reg.mv)
reg["buyer_league"] = reg.dst.map(lambda c: league.get(c, "untracked"))
reg["position"] = reg.position.fillna("Missing")
reg = reg[reg.age.between(15, 42)]
PSG = int(df.loc[df.to_name.eq("PSG"), "dst"].mode()[0]); BAR = int(df.loc[df.from_name.eq("Barcelona"), "src"].mode()[0])

def did_at(t):
    g = undirected_simple(build_graph(df, [t - 2, t - 1], "paid", clubs, names))
    dist = {}
    for s0 in (PSG, BAR):
        if s0 in g:
            for n, l in nx.single_source_shortest_path_length(g, s0).items():
                dist[n] = min(dist.get(n, 99), l)
    d = reg[reg.season.isin([t - 2, t - 1, t, t + 1])].copy()
    d["dist"] = d.dst.map(lambda c: dist.get(c, 99))
    d["band"] = np.select([d.dist <= 1, d.dist == 2], ["0-1", "2"], "3+")
    d["post"] = (d.season >= t).astype(int)
    d["near_post"] = ((d.band == "0-1") & (d.post == 1)).astype(int)
    d["mid_post"] = ((d.band == "2") & (d.post == 1)).astype(int)
    m = smf.ols("log_premium ~ C(band) + near_post + mid_post + age + I(age**2) + C(position) + C(buyer_league) + C(season)",
                data=d).fit(cov_type="cluster", cov_kwds={"groups": d.dst})
    lo, hi = m.conf_int().loc["near_post"]
    return {"event_season": season_label(t), "real_event": t == 2017, "near_post": m.params["near_post"],
            "ci_low": lo, "ci_high": hi, "p": m.pvalues["near_post"], "n": len(d)}

fd = pd.DataFrame([did_at(t) for t in [2016, 2017, 2019, 2021, 2023]]).set_index("event_season")
fd.to_csv(style.TAB / "did_fake_dates.csv")
fd.round(3)

# %% [markdown]
# ## 5. Stability of null-model z-scores to the random seeds

# %%
def mod(U, seed):
    return nx.community.modularity(U, nx.community.louvain_communities(U, seed=seed))
st = []
for s in [2017, 2023]:
    U = nx.Graph(undirected_simple(build_graph(df, [s], "paid", clubs, names)).edges())
    obs = mod(U, 1)
    for label, off in [("seeds 0–99", 0), ("seeds 1000–1099", 1000), ("seeds 5000–5099", 5000)]:
        nul = np.array([mod(rewire_undirected(U, seed=off + i), off + i) for i in range(100)])
        st.append({"season": season_label(s), "seed set": label, "modularity_z": zscore(obs, nul)})
st = pd.DataFrame(st)
st.to_csv(style.TAB / "null_seed_stability.csv", index=False)
st.pivot(index="seed set", columns="season", values="modularity_z").round(2)
