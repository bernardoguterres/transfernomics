# %% [markdown]
# # 12 · Blockbusters: Neymar's transfer among the most talked-about moves of the decade
# Is what we found around Neymar's transfer specific to it, or does every blockbuster summer look the
# same? We pick the most talked-about transfers of 2015/16-2025/26 by worldwide attention, not by fee
# alone, and put each through the transfer-level tests used for Neymar (notebook 02) plus the season-level
# significance test (notebooks 04, 05 and 11).
#
# **Attention.** For each candidate transfer (the five largest fees of every season, plus the most
# prominent free or low-fee moves) we use the daily page views of the player's Wikipedia article summed
# over eight language editions (`src/attention.py`, `data/external/wiki_pageviews.csv.gz`). A transfer's
# attention is the largest single-day excess over the player's normal level (median daily views 60-120
# days before) within the announcement window (45 days before the registered date to 10 days after).
# Match days of major international tournaments are left out of the window, as players' pages also peak
# then. The day of the peak is reported so that each peak can be checked against the announcement.
#
# **Tests for each case** (same rules as for Neymar):
# 1. *Where the money went*: the follow-the-money cascade (clubs reached, multiplier, Big-5 share), and its
#    reach relative to the other large sales after adjusting for fee and season (fit leaves the case out).
# 2. *Did prices rise faster near the shock?* The difference-in-differences of premiums by the buyer's
#    distance from the two clubs, two seasons before against the season of the move and the next, with a
#    placebo p from 200 random pairs of other elite clubs.
# 3. *Two-way trading*: reciprocal paying pairs touching the clubs the fee reached (notebook 11).
# 4. *Season level*: which panel metrics pass the significance test at the case's season (notebook 11,
#    two-season windows), and how many money and topology metrics move.
# 5. *Whose reciprocity rise?* The rise in two-way trading among funded clubs for the large sales of each
#    season, to see whether the 2017/18 rise belongs to that season's sales.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx
import statsmodels.formula.api as smf
import style
from networks import load_clean, club_names, build_graph, season_label
from metrics import undirected_simple
from cascade import trace, summarise
from clean import load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
BIG5 = set(clubs[clubs.group == "Big-5"].club_id)
paid = df[df.paid].copy()
ROOT = pathlib.Path.cwd().parent

# %% [markdown]
# ## 1. Attention: which transfers were talked about most?

# %%
pv = pd.read_csv(ROOT / "data" / "external" / "wiki_pageviews.csv.gz", parse_dates=["date"])
daily = pv.groupby(["player", "date"]).views.sum()
FREE = [("Lionel Messi", 2021), ("Lionel Messi", 2023), ("Cristiano Ronaldo", 2021), ("Cristiano Ronaldo", 2022),
        ("Kylian Mbappé", 2024), ("Karim Benzema", 2023), ("Neymar", 2023), ("Sergio Ramos", 2021)]
top_fee = paid[paid.season.between(2015, 2025)].sort_values("fee", ascending=False).groupby("season").head(5)
cand = pd.concat([top_fee, pd.concat([df[(df.player_name == p) & (df.season == s)].sort_values("date").tail(1)
                                      for p, s in FREE])]).drop_duplicates(["player_name", "season", "src", "dst"])
# Players' pages also spike on match days of the major international tournaments (Mbappé's two goals
# against Argentina on 30 June 2018, for example), so days of those tournaments are left out of the
# peak search, except the transfer's registered date and the day after it.
TOURNAMENTS = [("2016-06-03", "2016-07-10"),   # Copa América Centenario, Euro 2016
               ("2018-06-14", "2018-07-15"),   # World Cup 2018
               ("2019-06-14", "2019-07-19"),   # Copa América 2019, Africa Cup of Nations 2019
               ("2021-06-11", "2021-07-11"),   # Euro 2020, Copa América 2021
               ("2022-01-09", "2022-02-06"),   # Africa Cup of Nations 2021
               ("2022-11-20", "2022-12-18"),   # World Cup 2022
               ("2024-01-12", "2024-02-11"),   # Asian Cup 2023, Africa Cup of Nations 2023
               ("2024-06-14", "2024-07-14"),   # Euro 2024, Copa América 2024
               ("2025-06-14", "2025-07-13"),   # Club World Cup 2025
               ("2025-12-21", "2026-01-18")]   # Africa Cup of Nations 2025
in_tournament = pd.Series(False, index=pd.date_range("2015-07-01", "2026-06-30"))
for a, b in TOURNAMENTS:
    in_tournament[a:b] = True

rows = []
for _, r in cand.iterrows():
    s = daily.loc[r.player_name]
    base = s[(s.index >= r.date - pd.Timedelta(days=120)) & (s.index < r.date - pd.Timedelta(days=60))].median()
    w = s[(s.index >= r.date - pd.Timedelta(days=45)) & (s.index <= r.date + pd.Timedelta(days=10))]
    own = (w.index >= r.date.normalize()) & (w.index <= r.date.normalize() + pd.Timedelta(days=1))
    w = w[own | ~in_tournament.reindex(w.index, fill_value=False).to_numpy()]
    rows.append({"player": r.player_name, "season": int(r.season), "date": r.date.date(), "seller": names[r.src],
                 "buyer": names[r.dst], "fee_m": (r.fee if r.paid else 0) / 1e6, "src": int(r.src), "dst": int(r.dst),
                 "baseline_daily": base, "peak_excess": w.max() - base, "peak_day": w.idxmax().date(),
                 "peak_ratio": w.max() / base})
att = pd.DataFrame(rows).sort_values("peak_excess", ascending=False).reset_index(drop=True)
att["attention_rank"] = np.arange(1, len(att) + 1)
att.to_csv(style.TAB / "blockbuster_attention.csv", index=False)
att.head(20).round(1)

# %% [markdown]
# ## 2. Tests for each case
# The functions below repeat notebook 02's cascade and difference-in-differences for any transfer, and
# read the reciprocity and season-level results of notebook 11.

# %%
base = pd.read_csv(style.TAB / "cascade_baseline.csv")          # the ten largest sales of 2014/15-2023/24
rf = pd.read_csv(style.TAB / "reciprocity_funded_sales.csv")
sw = pd.read_csv(style.TAB / "sensitivity_step_width.csv")
sw2 = sw[sw.k == 2]
players = load_raw()["players"][["player_id", "date_of_birth", "position"]]
reg_all = paid[paid.mv > 0].merge(players, on="player_id", how="left")
reg_all["age"] = (reg_all.date - pd.to_datetime(reg_all.date_of_birth, errors="coerce")).dt.days / 365.25
reg_all["log_premium"] = np.log(reg_all.fee / reg_all.mv)
reg_all["buyer_league"] = reg_all.dst.map(lambda c: league.get(c, "untracked"))
reg_all["position"] = reg_all.position.fillna("Missing")
reg_all = reg_all[reg_all.age.between(15, 42)]
CONTROLS = "age + I(age**2) + C(position) + C(buyer_league) + C(season)"


def cascade_case(r):
    """Cascade of a paid case, and its reach relative to the other large sales (fit leaves the case out)."""
    seed = paid[(paid.player_name == r.player) & (paid.season == r.season) & (paid.src == r.src) & (paid.dst == r.dst)]
    if seed.empty:
        return {}
    seed = seed.iloc[0]
    fl = trace(paid, int(seed.src), int(seed.dst), seed.fee, seed.date, seed_index=seed.name)
    s = summarise(fl, league)
    g = fl[fl.hop > 0]
    out = {"clubs_reached": s["clubs_reached"], "multiplier": s["multiplier"],
           "big5_share": g[g.receiver.isin(BIG5)].amount.sum() / g.amount.sum() if g.amount.sum() > 0 else np.nan}
    if seed.name in set(base.seed_index):
        other = base[base.seed_index != seed.name]
        fit = smf.ols("np.log1p(clubs_reached) ~ np.log(seed_fee) + season", data=other).fit()
        res_o = np.log1p(other.clubs_reached) - fit.predict(other)
        me = base[base.seed_index == seed.name]
        res_c = float((np.log1p(me.clubs_reached) - fit.predict(me)).iloc[0])
        out["reach_pctile"] = float((res_o < res_c).mean())
        f = rf[rf.seed_index == seed.name]
        if len(f):
            o = rf[(rf.seed_index != seed.name) & rf.excess_rise.notna()]
            out.update(recip_pairs_prev=f.pairs_prev.iloc[0], recip_pairs=f.pairs.iloc[0], recip_z=f.z.iloc[0],
                       recip_rise=f.excess_rise.iloc[0], recip_pctile=float((o.excess_rise < f.excess_rise.iloc[0]).mean()))
    return out


def distances(g, sources):
    d = {}
    for s in sources:
        if s in g:
            for n, l in nx.single_source_shortest_path_length(g, s).items():
                d[n] = min(d.get(n, 99), l)
    return d


N_PLACEBO = 200


def did_case(r, outcome="log_premium", placebo=True):
    """Premium change for buyers <= 1 and 2 steps from the case's two clubs (pre-event paid network),
    seasons s-2, s-1 against s, s+1; the move itself is left out."""
    s = r.season
    pre, post = (s - 2, s - 1), (s, s + 1)
    g = undirected_simple(build_graph(df, list(pre), "paid", clubs))
    dist = distances(g, [r.src, r.dst])
    d = reg_all[reg_all.season.isin(pre + post)].copy()
    d = d[~((d.player_name == r.player) & (d.season == s) & (d.src == r.src) & (d.dst == r.dst))]
    d["dist"] = d.dst.map(lambda c: dist.get(c, 99))
    d["band"] = pd.Categorical(np.where(d.dist <= 1, "0-1", np.where(d.dist == 2, "2", "3+")), ["3+", "2", "0-1"])
    d["post"] = d.season.isin(post).astype(int)
    d["near_post"] = ((d.band == "0-1") & (d.post == 1)).astype(int)
    d["mid_post"] = ((d.band == "2") & (d.post == 1)).astype(int)
    m = smf.ols(f"{outcome} ~ C(band) + near_post + mid_post + {CONTROLS}", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.dst})
    ci = m.conf_int()
    if placebo:
        # the same model with random pairs of other elite clubs (top 32 by fees in the pre-event network)
        # as the "shock" clubs, as for Neymar in notebook 02; two-sided empirical p for the near term
        w = pd.Series(dict(g.degree(weight="weight")))
        elite = [c for c in w.nlargest(32).index if c not in (r.src, r.dst)]
        rng = np.random.default_rng(42)
        plac, plac_mid = [], []
        for _ in range(N_PLACEBO):
            pair = list(rng.choice(elite, 2, replace=False))
            dp = distances(g, pair)
            e = d.copy()
            e["dist"] = e.dst.map(lambda c: dp.get(c, 99))
            e["band"] = pd.Categorical(np.where(e.dist <= 1, "0-1", np.where(e.dist == 2, "2", "3+")), ["3+", "2", "0-1"])
            e["near_post"] = ((e.band == "0-1") & (e.post == 1)).astype(int)
            e["mid_post"] = ((e.band == "2") & (e.post == 1)).astype(int)
            fp = smf.ols(f"{outcome} ~ C(band) + near_post + mid_post + {CONTROLS}", data=e).fit().params
            plac.append(fp["near_post"]); plac_mid.append(fp["mid_post"])
        plac, plac_mid = np.array(plac), np.array(plac_mid)
        placebo_p = (np.sum(np.abs(plac) >= abs(m.params["near_post"])) + 1) / (len(plac) + 1)
        placebo_mid_p = (np.sum(np.abs(plac_mid) >= abs(m.params["mid_post"])) + 1) / (len(plac_mid) + 1)
    else:
        placebo_p = placebo_mid_p = np.nan
    return {"did_placebo_p": placebo_p, "did_placebo_mid_p": placebo_mid_p, "did_near": m.params["near_post"], "did_near_lo": ci.loc["near_post", 0], "did_near_hi": ci.loc["near_post", 1],
            "did_near_p": m.pvalues["near_post"], "did_mid": m.params["mid_post"], "did_mid_p": m.pvalues["mid_post"],
            "did_n": len(d)}


def season_case(s):
    """Season-level significance test at the case's season (two-season windows, notebook 11)."""
    x = sw2[sw2.date == s]
    if x.empty:
        return {"season_testable": False}
    moved = x[x.rank_baseline <= 2]
    return {"season_testable": True, "moved_money": int((moved.kind == "money").sum()),
            "moved_topology": int((moved.kind == "topology").sum()),
            "passes": "; ".join(x[x.passes].metric), "n_pass": int(x.passes.sum())}

# %% [markdown]
# ## 3. The cases
# Neymar's move is the reference. The comparison cases are the four most talked-about transfers outside the
# two focal periods (Neymar's season 2017/18, and 2022/23-2023/24, when Ronaldo joined Al-Nassr and the
# Saudi spending began). Mbappé's 2018 entry is the obligatory purchase registered on 1 July 2018, during
# the World Cup; his move was announced on 31 August 2017, in Neymar's summer, so it is not a separate case.

# %%
FOCAL_SEASONS = {2017, 2022, 2023}
pool = att[~att.season.isin(FOCAL_SEASONS) & ~((att.player == "Kylian Mbappé") & (att.season == 2018))]
cases = pd.concat([att[(att.player == "Neymar") & (att.season == 2017)], pool.head(4)]).reset_index(drop=True)
out = []
for _, r in cases.iterrows():
    row = {k: r[k] for k in ["player", "season", "date", "seller", "buyer", "fee_m", "peak_excess", "peak_day",
                             "attention_rank"]}
    row.update(cascade_case(r) if r.fee_m > 0 else {})
    row.update(did_case(r))
    row.update(season_case(int(r.season)))
    out.append(row)
cs = pd.DataFrame(out)
cs.to_csv(style.TAB / "blockbuster_cases.csv", index=False)
cs.T

# %% [markdown]
# ## 4. Figure: attention against fee

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH * 0.58, 2.7))
x = att.fee_m.where(att.fee_m > 0, 6)          # free transfers drawn at the left edge
is_case = att.set_index(["player", "season"]).index.isin(cases.set_index(["player", "season"]).index)
ax.scatter(x[~is_case], att.peak_excess[~is_case] / 1e3, s=14, color=style.GREY, alpha=0.7, lw=0)
for (_, r), xi in zip(att[is_case].iterrows(), x[is_case]):
    ney = r.player == "Neymar"
    ax.scatter(xi, r.peak_excess / 1e3, s=34, color=style.BLUE if ney else style.ORANGE, zorder=3, lw=0)
LABELS = {("Cristiano Ronaldo", 2021): (0, 10, "center"), ("Cristiano Ronaldo", 2018): (4, 8, "left"), ("Lionel Messi", 2021): (5, -2, "left"), ("Kylian Mbappé", 2024): (5, -6, "left")}
for (_, r), xi in zip(att[is_case].iterrows(), x[is_case]):
    dx, dy, ha = LABELS.get((r.player, r.season), (5, 3, "left"))
    name = {"Cristiano Ronaldo": "Ronaldo", "Lionel Messi": "Messi", "Kylian Mbappé": "Mbappé"}.get(r.player, r.player)
    label = f"{name} to\n{r.buyer}" if r.player == "Kylian Mbappé" else f"{name} to {r.buyer}"
    ax.annotate(label, (xi, r.peak_excess / 1e3), xytext=(dx, dy),
                textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=style.INK)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([6, 20, 50, 200]); ax.set_xticklabels(["free", "20", "50", "200"])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel("Transfer fee (EUR m, log scale)")
ax.set_ylabel("Peak extra page views\n(thousands, log scale)")
ax.set_ylim(1, 1e4); ax.set_xlim(4.5, 2600)
fig.tight_layout()
style.save(fig, "fig_attention")

# %% [markdown]
# ## 5. Was the 2017/18 rise in two-way trading a property of that season's large sales?
# For each of the ten largest sales of every season (notebook 11), the rise in reciprocal paying pairs among
# the clubs the fee reached, beyond what their numbers of partners imply. We compare the 2017/18 sales with
# the others: how many are among the largest rises, and a permutation test of the season median. Sales of
# one season share clubs, so they are not independent; the permutation p is a guide, not an exact test.

# %%
from scipy.stats import hypergeom, mannwhitneyu
rr = rf.dropna(subset=["excess_rise"]).reset_index(drop=True)
TOP = 14
top = rr.nlargest(TOP, "excess_rise")
in17 = (rr.season == 2017).to_numpy()
season_median = rr.groupby("season").excess_rise.median()
rng = np.random.default_rng(0)
obs = np.median(rr.excess_rise[in17])
perm = [np.median(rng.permutation(rr.excess_rise.to_numpy())[in17]) >= obs for _ in range(10000)]
wave = pd.DataFrame([{
    "n_sales": len(rr), "n_2017": int(in17.sum()), "top": TOP, "top_2017": int((top.season == 2017).sum()),
    "hypergeom_p": hypergeom.sf((top.season == 2017).sum() - 1, len(rr), in17.sum(), TOP),
    "median_2017": obs, "median_other_max": season_median.drop(2017).max(),
    "season_other_max": int(season_median.drop(2017).idxmax()),
    "perm_p": (sum(perm) + 1) / (len(perm) + 1),
    "mannwhitney_p": mannwhitneyu(rr.excess_rise[in17], rr.excess_rise[~in17], alternative="greater").pvalue,
    "top_2017_players": "; ".join(top[top.season == 2017].player)}])
wave.to_csv(style.TAB / "reciprocity_wave_2017.csv", index=False)
print(season_median.round(2).to_dict())
wave.T

# %% [markdown]
# ## 6. Fact-check of the cases
# Fees and dates compared with club statements and press reports (accessed December 2026).

# %%
facts = pd.DataFrame([
    ("Ronaldo, Real Madrid → Juventus (Jul 2018)", 117.0, "€100m + €12m additional costs (Juventus statement, 10 Jul 2018)",
     "✓ (incl. costs)", "https://www.juventus.com/en/news/articles/amp/cristiano-ronaldo-signs-for-juventus"),
    ("Ronaldo, Juventus → Man Utd (Aug 2021)", 17.0, "€15m + up to €8m add-ons (Juventus statement, 31 Aug 2021)",
     "✓ (within range)", "https://www.thenationalnews.com/sport/football/2021/08/31/juventus-confirm-15m-deal-with-manchester-united-for-cristiano-ronaldo"),
    ("Messi, Barcelona → PSG (Aug 2021)", 0.0, "free; contract expired 30 Jun 2021 and could not be renewed under LaLiga's financial rules; signed 10 Aug 2021",
     "✓", "https://www.aljazeera.com/news/2021/8/10/messi-signs-two-year-contract-with-psg-after-leaving-barcelona"),
    ("Mbappé, PSG → Real Madrid (Jul 2024)", 0.0, "free; announced 3 Jun 2024, joined 1 Jul 2024",
     "✓", "https://www.aljazeera.com/sports/2024/6/3/real-madrid-sign-frances-kylian-mbappe-on-free-transfer-after-psg-exit"),
], columns=["item", "dataset_eur_m", "independent_report", "verdict", "source"])
facts.to_csv(style.TAB / "blockbuster_fact_check.csv", index=False)
facts
