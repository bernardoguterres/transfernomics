# %% [markdown]
# # 05 · Robustness and evaluation
# 1. External validation: key fees and events fact-checked against independent sources; dataset
#    totals compared with FIFA's published figures
# 2. Fee uncertainty: the Neymar cascade with the higher reported Coutinho fee
# 3. Coverage controls: tracked-only network, balanced panel
# 4. Placebo event dates
# 5. Sensitivity to the cleaning rules

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import Image
import style; style.apply()
from networks import balanced_panel, load_clean, build_graph, club_names, SEASONS, season_label
from metrics import undirected_simple, rich_club_top, group_flows, basic_properties, strength_concentration
from nulls import rewire_undirected, rewire_directed, zscore
from cascade import trace, summarise
from clean import clean, CleanConfig, load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
paid = df[df.paid].copy()

# %% [markdown]
# ## 1a. Fact-check of the focal transfers and events
# Each dataset value is compared with independent press reports (accessed 17 Nov 2026). Fees in
# football are rarely officially disclosed; reported figures differ on whether add-ons are included.

# %%
def ds_fee(player, season):
    r = df[(df.player_name == player) & (df.season == season)]
    return r.fee.iloc[0] / 1e6 if len(r) else np.nan

facts = pd.DataFrame([
    ["Neymar, Barcelona → PSG (Aug 2017)", ds_fee("Neymar", 2017), "€222m", "✓",
     "https://www.euronews.com/2023/08/14/psg-and-al-hilal-agree-on-90m-transfer-fee-for-neymar"],
    ["Dembélé, Dortmund → Barcelona (Aug 2017)", ds_fee("Ousmane Dembélé", 2017),
     "about €105m fixed, €148m in total with bonuses", "✓ (with bonuses)",
     "https://www.beinsports.com/en-us/soccer/la-liga/articles-video/barcelona-s-total-payment-for-ousmane-demb%C3%A9l%C3%A9-revealed-2024-09-12"],
    ["Coutinho, Liverpool → Barcelona (Jan 2018)", ds_fee("Philippe Coutinho", 2017),
     "€160m (£142m)", "✗ dataset lower",
     "https://www.euronews.com/2018/01/06/liverpool-midfielder-coutinho-joins-barcelona-in-big-bucks-deal"],
    ["Mbappé, Monaco → PSG (loan 2017, permanent 2018)", ds_fee("Kylian Mbappé", 2018),
     "up to €180m, agreed for 2018", "✓",
     "https://www.si.com/soccer/2017/08/31/psg-officially-announce-loan-capture-kylian-mbappe-ahead-permanent-deal-2018"],
    ["Van Dijk, Southampton → Liverpool (Jan 2018)", ds_fee("Virgil van Dijk", 2017), "£75m ≈ €84m", "✓",
     "https://www.si.com/soccer/2017/12/27/liverpool-and-southampton-officially-confirm-world-record-deal-defender-virgil-van-dijk"],
    ["Ronaldo, Man Utd → Al-Nassr (Jan 2023)", None, "free transfer (contract terminated Nov 2022)", "✓ (bridged)",
     "https://global.espn.com/football/story/_/id/37800506/newcastle-owners-take-control-cristiano-ronaldo-saudi-club-al-nassr"],
    ["Neymar, PSG → Al-Hilal (Aug 2023)", ds_fee("Neymar", 2023), "≈ €90m", "✓",
     "https://www.thescore.com/news/2692005"],
    ["PIF takes 75% of Al-Hilal, Al-Nassr, Al-Ittihad, Al-Ahli", np.nan, "announced 5 June 2023", "✓ (date used)",
     "https://www.thenationalnews.com/sport/football/2023/06/05/pif-takes-control-of-al-hilal-al-nassr-al-ittihad-and-al-ahli-in-saudi-pro-league"],
], columns=["item", "dataset_eur_m", "independent_report", "verdict", "source"])
facts.to_csv(style.TAB / "fact_check.csv", index=False)
facts.drop(columns="source").round(2)

# %% [markdown]
# ## 1b. Dataset totals vs FIFA Global Transfer Report
# FIFA reports **international** transfers in **US dollars** by **calendar year**; the dataset covers
# domestic and international moves, in euros, for players linked to tracked leagues. Levels therefore
# differ by construction, so we compare unit-free quantities: year-on-year growth and correlation.
# Annual exchange-rate drift (a few per cent) is a remaining source of error in this comparison.
#
# FIFA figures (USD bn): 2019 7.33, 2021 4.86, 2022 6.50, 2023 9.63 (later revised to 9.66; we keep
# the figure FIFA published with its +48.1% rise on 2022), 2024 8.59,
# 2025 13.08. 2020 is omitted because FIFA's reports state it only implicitly.
# Saudi clubs: USD 970m in 2023 vs USD 50.4m in 2022 (FIFA, Jan 2024).

# %%
FIFA = pd.Series({2019: 7.33, 2021: 4.86, 2022: 6.50, 2023: 9.63, 2024: 8.59, 2025: 13.08}, name="FIFA_usd_bn")
FIFA_SOURCES = {
    2019: "https://inside.fifa.com/news/fifa-publishes-global-transfer-report-2022-with-all-time-record-setting-numbers",
    2021: "https://tr.fifa.com/media-releases/fifa-publishes-global-transfer-report-2021",
    2022: "https://inside.fifa.com/news/fifa-publishes-global-transfer-report-2022-with-all-time-record-setting-numbers",
    2023: "https://inside.fifa.com/en/news/fifa-international-transfer-snapshot-confirms-record-breaking-figures",
    2024: "https://insideworldfootball.com/?p=158888",
    2025: "https://www.ewn.co.za/mens-football-transfer-fees-hit-record-13-billion-fifa",
}
comp = load_raw()["competitions"].set_index("competition_id").country_name.to_dict()
country = {c: comp.get(l) for c, l in league.items()}
p = paid.assign(year=paid.date.dt.year)
p["intl_tracked"] = p.src.map(country).notna() & p.dst.map(country).notna() & (p.src.map(country) != p.dst.map(country))
p["intl_or_unknown"] = ~(p.src.map(country).notna() & p.dst.map(country).notna() & (p.src.map(country) == p.dst.map(country)))
cal = pd.DataFrame({
    "dataset_all_eur_bn": p.groupby("year").fee.sum() / 1e9,
    "dataset_intl_eur_bn": p[p.intl_or_unknown].groupby("year").fee.sum() / 1e9,
}).loc[2015:2025]
val = cal.join(FIFA, how="inner")
val["ratio_intl_to_fifa"] = val.dataset_intl_eur_bn / val.FIFA_usd_bn
for c in ["dataset_all_eur_bn", "dataset_intl_eur_bn", "FIFA_usd_bn"]:
    val[f"{c}_yoy"] = val[c] / val[c].shift(1)
r_p, p_p = stats.pearsonr(val.dataset_intl_eur_bn, val.FIFA_usd_bn)
r_s, p_s = stats.spearmanr(val.dataset_intl_eur_bn, val.FIFA_usd_bn)
val.to_csv(style.TAB / "fifa_validation.csv")
print(f"Pearson r = {r_p:.3f} (p = {p_p:.3f}); Spearman rho = {r_s:.3f} (p = {p_s:.3f}); n = {len(val)} years")
val.round(3)

# %%
sa_year = p[p.dst.isin(SAUDI) & ~p.src.isin(SAUDI)].groupby("year").fee.sum() / 1e6
sa_cmp = pd.DataFrame({"dataset_eur_m": sa_year.reindex([2022, 2023]),
                       "FIFA_usd_m": pd.Series({2022: 50.4, 2023: 970.0})})
sa_cmp.loc["growth 2023/2022"] = sa_cmp.loc[2023] / sa_cmp.loc[2022]
sa_cmp.to_csv(style.TAB / "fifa_validation_saudi.csv")
sa_cmp.round(2)

# %%
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.7))
yrs = list(val.index)
ax.plot(yrs, val.dataset_intl_eur_bn / val.dataset_intl_eur_bn.loc[2022] * 100, color=style.BLUE, marker="o",
        label="Dataset: international + unknown-country paid transfers (EUR)")
ax.plot(yrs, val.FIFA_usd_bn / val.FIFA_usd_bn.loc[2022] * 100, color=style.INK2, marker="s", ls="--",
        label="FIFA Global Transfer Report: international fees (USD)")
ax.axhline(100, color=style.GRID, lw=0.8, zorder=0)
ax.set_xticks(yrs); ax.set_ylabel("Calendar-year total\n(index, 2022 = 100)")
ax.legend(loc="upper left", fontsize=8.5)
ax.text(0.99, 0.04, f"Pearson r = {r_p:.2f}, Spearman ρ = {r_s:.2f} (n = {len(val)})", transform=ax.transAxes,
        ha="right", fontsize=8.5, color=style.INK2)
style.save(fig, "fig_fifa_validation")
Image(str(style.FIG / "fig_fifa_validation.png"))

# %% [markdown]
# ## 2. Fee uncertainty: Neymar cascade with Coutinho at €160m (reported total incl. add-ons)

# %%
PSG = int(df.loc[df.to_name.eq("PSG"), "dst"].mode()[0]); BAR = int(df.loc[df.from_name.eq("Barcelona"), "src"].mode()[0])
seed = paid[(paid.player_name == "Neymar") & (paid.season == 2017)].iloc[0]
alt = paid.copy()
alt.loc[(alt.player_name == "Philippe Coutinho") & (alt.season == 2017), "fee"] = 160e6
fee_sens = pd.DataFrame({
    "dataset fees": summarise(trace(paid, BAR, PSG, seed.fee, seed.date, seed_index=seed.name), league),
    "Coutinho = €160m": summarise(trace(alt, BAR, PSG, seed.fee, seed.date, seed_index=seed.name), league),
}).T
fee_sens.to_csv(style.TAB / "cascade_fee_sensitivity.csv")
fee_sens.round(2)

# %% [markdown]
# ## 3–5. Headline results under coverage controls and alternative cleaning rules
# Each variant recomputes the headline numbers from scratch:
# * **Neymar:** cascade reach (clubs), step change in the Gini of spending at 17/18 (rank among 9 dates)
# * **Ronaldo:** Saudi sink index of fees in 23/24, Saudi spending rank among leagues in 23/24, step change
#   in the share of fees spent outside the Big-5 (rank), and step change in modularity z (rank)
#
# Variants: baseline; **tracked-only** (both clubs among the 796 tracked clubs — removes the coverage
# artefact of untracked peripheral clubs); **balanced panel** (only clubs active in the paid layer in at
# least 10 of the 12 seasons); **loans kept**; **no free-agent bridging**; **all youth moves dropped**.

# %%
import networkx as nx
from networks import season_graphs
from panel import MONEY, TOPO, load_panels, step_pct
BIG5 = set(clubs[clubs.group == "Big-5"].club_id)
TRACKED = set(clubs.club_id)
CANDS = list(range(2016, 2025))

def step_rank(y, t):
    d = pd.Series({c: y.loc[[c, c + 1]].mean() - y.loc[[c - 2, c - 1]].mean() for c in CANDS})
    return d[t], int((d.abs() >= abs(d[t])).sum())

def mod_x(g, n=100):
    U = nx.Graph(undirected_simple(g).edges())
    obs = nx.community.modularity(U, nx.community.louvain_communities(U, seed=1))
    nul = []
    for i in range(n):
        h = rewire_undirected(U, seed=i)
        nul.append(nx.community.modularity(h, nx.community.louvain_communities(h, seed=i)))
    return obs - np.mean(nul)

def headline(d, keep_nodes=None, modx=None):
    if keep_nodes is not None:
        d = d[d.src.isin(keep_nodes) & d.dst.isin(keep_nodes)]
    pd_ = d[d.paid]
    gs = season_graphs(d, "paid", clubs)
    gini = pd.Series({s: strength_concentration(g, 20)["gini_in"] for s, g in gs.items()})
    nb5 = pd.Series({s: (lambda x: x[~x.dst.isin(BIG5)].fee.sum() / x.fee.sum())(pd_[pd_.season == s]) for s in SEASONS})
    if modx is None:                              # cleaning variants: 100 randomisations of their own networks
        modx = pd.Series({s: mod_x(g) for s, g in gs.items()})
    # Neymar cascade
    sd = pd_[(pd_.player_name == "Neymar") & (pd_.season == 2017)].iloc[0]
    casc = summarise(trace(pd_, int(sd.src), int(sd.dst), sd.fee, sd.date, seed_index=sd.name), league)
    # Saudi sink and league rank 23/24
    g23 = gs[2023]
    sink = group_flows(g23, SAUDI)["sink_index_w"]
    m = lambda n: f"L:{league[n]}" if n in league else n
    H = nx.DiGraph()
    for u, v, e in g23.edges(data=True):
        a, b = m(u), m(v)
        if a != b:
            H.add_edge(a, b, weight=H[a][b]["weight"] + e["weight"] if H.has_edge(a, b) else e["weight"])
    Ls = [n for n in H if isinstance(n, str) and n.startswith("L:")]
    srank = pd.Series(dict(H.in_degree(weight="weight")))[Ls].rank(ascending=False).get("L:SA1", np.nan)
    gd, gr = step_rank(gini, 2017); nd, nr = step_rank(nb5, 2023); md, mr = step_rank(modx, 2023)
    return {"Neymar cascade: clubs reached": casc["clubs_reached"], "Neymar cascade: multiplier": casc["multiplier"],
            "Neymar: Gini step (rank/9)": f"{gd:+.3f} ({gr})",
            "Saudi sink index 23/24": sink, "Saudi spending rank 23/24": srank,
            "Ronaldo: non-Big-5 share step (rank/9)": f"{nd:+.3f} ({nr})",
            "Ronaldo: modularity step (rank/9)": f"{md:+.3f} ({mr})"}

raw = load_raw()
def variant(cfg):
    d, _ = clean(cfg, raw=raw)
    d = d.copy(); return d

BALANCED = balanced_panel(df)
PANELS = load_panels()                            # src/panel.py: 1,000 randomisations
print("balanced-panel clubs:", len(BALANCED))

variants = {
    "Baseline": headline(df, modx=PANELS["baseline"].modularity_x),
    "Tracked clubs only": headline(df, TRACKED, PANELS["tracked"].modularity_x),
    "Balanced panel (≥10 seasons)": headline(df, BALANCED, PANELS["balanced"].modularity_x),
    "Loans kept": headline(variant(CleanConfig(drop_loans=False))),
    "No free-agent bridging": headline(variant(CleanConfig(bridge_free_agents=False))),
    "All youth moves dropped": headline(variant(CleanConfig(drop_all_youth=True))),
}
rob = pd.DataFrame(variants).T
rob.to_csv(style.TAB / "robustness_headlines.csv")
rob

# %% [markdown]
# **Reading.** Stable across every variant: the Saudi sink index (0.97-1.00 in 23/24), the league's
# spending rank (2nd or 3rd) and the Neymar cascade multiplier (3.3-3.6). Only four Saudi clubs are in the balanced
# panel, because few are active in at least 10 of the 12 seasons. The shift of spending outside the Big-5 is the
# largest change of all 9 dates in every variant. The rise in
# modularity (excess over its null) at the Ronaldo event is one of the two largest changes on all clubs but not on the balanced panel, so
# part of it reflects the changing set of clubs in the data rather than a rewiring of established clubs.
# **Not robust:** the Neymar-era rise in the concentration of spending (Gini step) — rank 2 in the
# baseline and all cleaning variants, but rank 9 (tracked-only) and 6 (balanced panel), where its sign is
# reversed. It depends on peripheral, untracked clubs whose coverage changes over time, so it is reported as fragile.
#
# Placebo dates are built into the main test (notebook 04): every step change is ranked against the
# same change at all 9 possible dates, and the Neymar distance-DiD is compared with 200 random elite
# seed pairs (notebook 02).

# %% [markdown]
# ## 6. Which changes are robust? Size, rank and robustness
# A change at an event counts as **robust** (column `significant` in the tables, which is not a significance test) only if it is (i) at least 5% of the level before the
# event (a smaller change is usually treated as no change), (ii) one of the two largest steps of the nine
# candidate dates (notebook 04), and (iii) still one of the two largest on the tracked-only network and on
# the balanced panel. We check every metric that "moved" (rank ≤ 2) at either event in notebook 04.
# Percentages use the same two-season windows as the step test: the step in the excess over the null as a share of
# the raw level before the event, and for fees the change in euros.

# %%
steps = pd.read_csv(style.TAB / "shock_step_tests.csv")
moved = steps[steps.rank_of_9 <= 2]
EV_T = {"Neymar": 2017, "Ronaldo": 2023}

def pct(y, t):
    b = y.loc[[t - 2, t - 1]].mean()
    return (y.loc[[t, t + 1]].mean() - b) / abs(b)

NETS = {k: PANELS[k] for k in ("baseline", "tracked", "balanced")}
sig = []
for _, r in moved.iterrows():
    t = EV_T[r.event]; m = r.metric
    row = {"event": r.event, "metric": m, "kind": r.kind,
           "pct_change": step_pct(NETS["baseline"], m, t)}
    for k, P in NETS.items():
        row[f"rank_{k}"] = step_rank(P[m], t)[1]
    row["significant"] = (abs(row["pct_change"]) >= 0.05) and all(row[f"rank_{k}"] <= 2 for k in NETS)
    sig.append(row)
sig = pd.DataFrame(sig)
sig.to_csv(style.TAB / "significance_check.csv", index=False)
sig.round(3)

# %% [markdown]
# **Placebo dates.** The rule is a robustness filter, not a calibrated test: with nine dates, a rank of 1
# corresponds to p = 1/9 if the dates were exchangeable. To see how often it fires without an event, the
# same rule is applied at every candidate date to the metrics of the table above.

# %%
pl = []
for m in sig.metric.unique():
    for c in CANDS:
        row = {"metric": m, "date": c, "pct_change": step_pct(NETS["baseline"], m, c)}
        for k, P in NETS.items():
            row[f"rank_{k}"] = step_rank(P[m], c)[1]
        row["passes"] = bool(abs(row["pct_change"]) >= 0.05 and all(row[f"rank_{k}"] <= 2 for k in NETS))
        pl.append(row)
pl = pd.DataFrame(pl)
pl.to_csv(style.TAB / "significance_all_dates.csv", index=False)
pl[pl.passes].round(3)

# %%
# The thresholds and the balanced panel are choices. Vary the size (2.5%, 5%, 10%) and the rank (top one, two,
# three), and replace the balanced panel, which has no Saudi club, by the same panel plus the Saudi clubs.
th = []
for third in ("balanced", "balanced_saudi"):
    use = {k: PANELS[k] for k in ("baseline", "tracked", third)}
    for size in (0.025, 0.05, 0.10):
        for top in (1, 2, 3):
            for ev, t in EV_T.items():
                for m in MONEY + TOPO:
                    rk = max(step_rank(P[m], t)[1] for P in use.values())
                    if rk <= top and abs(step_pct(PANELS["baseline"], m, t)) >= size:
                        th.append({"control": third, "size": size, "top": top, "event": ev, "metric": m, "worst_rank": rk})
th = pd.DataFrame(th)
th.to_csv(style.TAB / "rule_thresholds.csv", index=False)
th.groupby(["control", "size", "top", "event"]).metric.agg(", ".join)

# %%
# A step uses four seasons, so dates less than four seasons apart share some. Rank each event only against the four
# dates whose seasons do not overlap its own: which changes of at least 5% are the largest on every set of clubs?
ov = []
for ev, t in EV_T.items():
    apart = [d for d in range(2016, 2025) if abs(d - t) >= 4]
    for m in MONEY + TOPO:
        big = {n: abs(step_rank(P[m], t)[0]) > max(abs(step_rank(P[m], d)[0]) for d in apart)
               for n, P in PANELS.items() if n in ("baseline", "tracked", "balanced")}
        ov.append({"event": ev, "metric": m, "pct_change": step_pct(PANELS["baseline"], m, t),
                   "largest_everywhere": all(big.values()) and abs(step_pct(PANELS["baseline"], m, t)) >= 0.05})
ov = pd.DataFrame(ov)
ov.to_csv(style.TAB / "overlap_dates.csv", index=False)
ov[ov.largest_everywhere]

# %%
# Reciprocated fee-paying pairs (clubs that paid each other in the same season) around Neymar's transfer,
# and the share of them between two clubs of the same tracked league.
lg = clubs.set_index("club_id").league.to_dict()
pairs = []
for k, P in NETS.items():
    for s in (2016, 2017, 2018):
        pairs.append({"network": k, "season": s, "recip_pairs": int(P.loc[s, "recip_pairs"])})
gs_base = season_graphs(df, "paid", clubs)
same = {s: [lg.get(u) is not None and lg.get(u) == lg.get(v) for u, v in {tuple(sorted(e)) for e in gs_base[s].edges
        if gs_base[s].has_edge(e[1], e[0])}] for s in (2016, 2017, 2018)}
recip_pairs = pd.DataFrame(pairs).pivot(index="season", columns="network", values="recip_pairs")
recip_pairs["same_league_baseline"] = [sum(same[s]) for s in recip_pairs.index]
recip_pairs.to_csv(style.TAB / "reciprocated_pairs.csv")
recip_pairs

# %%
# Clustering in countable terms: closed triangles (three clubs that all trade with each other) and the clubs in one.
tri = []
for s, g in gs_base.items():
    k = nx.triangles(undirected_simple(g))
    tri.append({"season": s, "triangles": sum(k.values()) // 3, "clubs_in_triangle": sum(v > 0 for v in k.values()), "clubs": len(k)})
tri = pd.DataFrame(tri)
tri.to_csv(style.TAB / "triangles.csv", index=False)
tri

# %%
# Which pairs are they? List the 2017/18 reciprocated pairs and flag those involving a club that received part of
# Neymar's fee in the first two steps of the follow-the-money cascade (notebook 02, same rule).
paid = df[df.paid].copy()
names = club_names(df)
PSG = int(df.loc[df.to_name.eq("PSG"), "dst"].mode()[0])
BAR = int(df.loc[df.from_name.eq("Barcelona"), "src"].mode()[0])
seed = paid[(paid.player_name == "Neymar") & (paid.season == 2017)].iloc[0]
ney = trace(paid, BAR, PSG, seed.fee, seed.date, seed_index=seed.name)
funded = set(ney.loc[ney.hop.between(1, 2), "receiver"])
g17 = gs_base[2017]
plist = pd.DataFrame([{"club_a": names.get(u), "club_b": names.get(v), "league_a": lg.get(u, "untracked"),
                       "league_b": lg.get(v, "untracked"), "fee_a_to_b_m": g17[u][v]["weight"] / 1e6,
                       "fee_b_to_a_m": g17[v][u]["weight"] / 1e6, "neymar_funded": (u in funded) or (v in funded) or BAR in (u, v)}
                      for u, v in sorted({tuple(sorted(e)) for e in g17.edges if g17.has_edge(e[1], e[0])})])
plist.to_csv(style.TAB / "reciprocated_pairs_2017.csv", index=False)
plist.round(1)

# %%
# Is the 2023/24 rise in the giant-component share a Saudi effect? Recompute it without the Saudi clubs.
no_sa = PANELS["no_saudi"]
giant_att = pd.DataFrame({"network": ["all clubs", "Saudi clubs removed"],
                          "pct_change": [step_pct(NETS["baseline"], "giant_frac_x", 2023), step_pct(no_sa, "giant_frac_x", 2023)],
                          "rank_of_9": [step_rank(NETS["baseline"].giant_frac_x, 2023)[1], step_rank(no_sa.giant_frac_x, 2023)[1]]})
giant_att.to_csv(style.TAB / "giant_saudi_attribution.csv", index=False)
giant_att.round(3)

# %% [markdown]
# **Reading.** Only changes that are large, unusual for their series *and* stable under the coverage controls count as
# robust; see the report's Section 4.3 for the result.
