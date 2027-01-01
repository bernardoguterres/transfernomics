"""Check every qualitative claim made in report/main.tex against the analysis outputs.

The report quotes numbers through generated macros (src/report_numbers.py), but words such as
"stayed in the bottom half" or "on every set of clubs" are prose. Each such claim is encoded here as
an assertion on tables/*.csv, so that if the data or the analysis change, a claim that is no longer
true makes this script fail instead of silently surviving into the submitted report.

Usage:  python src/check_claims.py      (exit code 1 if any claim fails)
"""
from __future__ import annotations

import pathlib
import re
import sys

import numpy as np
import pandas as pd

TAB = pathlib.Path(__file__).resolve().parents[1] / "tables"
t = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
results = []


def claim(text, ok, detail=""):
    results.append((bool(ok), text, detail))


# --- Section 3: data and basic properties ---------------------------------------------------------
pl = t("powerlaw_fits")
claim("Lognormal beats power law for every degree/strength distribution (R < 0, p < 0.05)",
      (pl.R_pl_vs_ln < 0).all() and (pl.p < 0.05).all(), pl[["R_pl_vs_ln", "p"]].round(3).to_dict("list"))
bp = t("basic_properties")
claim("Paid layer is assortative in every season, above the null (z > 2)",
      ((bp[bp.layer == "paid"].assortativity > 0) & (bp[bp.layer == "paid"].assortativity_z > 2)).all())
claim("All networks are sparse (density below 0.3%, far under the 5% coursework ceiling)",
      (bp.density < 0.003).all(), f"max density {bp.density.max():.4f}")
ac = t("assortativity_check", index_col=0)
claim("Assortativity fall is unchanged without Saudi clubs (|diff| < 0.02 in the last season)",
      abs(ac["all clubs"].iloc[-1] - ac["without Saudi clubs"].iloc[-1]) < 0.02)
zm = t("assort_range")
_zr = (zm.r - zm.r_rand) / zm.r_rand_sd
claim("Giant-component assortativity is not forced by the degree sequence: connected randomisations are "
      "disassortative (r_rand < 0), observed r exceeds r_rand by > 2 sd, and r sits in the middle third of "
      "[r_min, r_max], in every Table 1 network",
      (zm.r_rand < 0).all() and (_zr > 2).all() and zm.position.between(1 / 3, 2 / 3).all()
      and (zm.r_min < zm.r_rand).all() and (zm.r_rand < zm.r_max).all() and zm.converged_max.all() and zm.converged_min.all(),
      {"z": _zr.round(1).tolist(), "position": zm.position.round(2).tolist()})
_zp = zm[zm.layer == "paid"].set_index("season").position
claim("Paid layer: position of r in [r_min, r_max] moves by < 0.05 at both events (16/17->17/18, 22/23->23/24)",
      abs(_zp[2017] - _zp[2016]) < 0.05 and abs(_zp[2023] - _zp[2022]) < 0.05, _zp.round(3).to_dict())
sw = t("small_world")
claim("Small world: path length within 10% of Erdos-Renyi G(N, L) in every Table 1 network; clustering above "
      "the ER mean everywhere and more than 10x it in the movement layer",
      sw.path_ratio.between(0.9, 1.1).all() and (sw.clustering_ratio > 1).all()
      and (sw[sw.layer == "movement"].clustering_ratio > 10).all(),
      sw[["path_ratio", "clustering_ratio"]].round(2).to_dict("list"))

_cl = pd.read_csv(TAB.parent / "data" / "processed" / "transfers_clean.csv.gz")
_w = _cl[_cl.season.between(2014, 2025)]
_yr = pd.read_csv(TAB.parent / "data" / "processed" / "youth_mapping_report.csv")
_unm = set(_yr[_yr.parent_id.isna()].club_id.astype(int))
_cnt = pd.concat([_w.src, _w.dst]); _cnt = _cnt[_cnt.isin(_unm)].value_counts()
_touch = _w.src.isin(_unm) | _w.dst.isin(_unm)
_fee_share = _w[_touch & _w.paid].fee.sum() / _w[_w.paid].fee.sum()
claim("Unmapped youth sides are mostly small: most have at most 5 moves in 2014/15-2025/26 and they "
      "touch under 1% of fees", (_cnt <= 5).mean() > 0.75 and _fee_share < 0.01,
      f"share <= 5 moves {(_cnt <= 5).mean():.3f}, fee share {_fee_share:.4f}")

clubs_t = pd.read_csv(TAB.parent / "data" / "processed" / "clubs.csv")
comp_t = pd.read_csv(TAB.parent / "data" / "raw" / "competitions.csv.gz")
claim("The dataset tracks 65 competitions, 31 of them domestic leagues (as stated)",
      len(comp_t) == 65 and (comp_t["type"] == "domestic_league").sum() == 31)
claim("The tracked set has 796 clubs, 21 of them in the Saudi Pro League (as stated)",
      len(clubs_t) == 796 and (clubs_t.league == "SA1").sum() == 21)

# --- Part A -----------------------------------------------------------------------------------------
ns = pd.read_csv(TAB / "neymar_summary.csv", index_col=0).iloc[:, 0]
claim("Neymar cascade is large but not exceptional for its size (reach percentile < 95%)",
      float(ns["resid_pct_clubs"]) < 0.95, f"{float(ns['resid_pct_clubs']):.2f}")
claim("Neymar reaches the most clubs in absolute terms among the six largest sales",
      t("cascade_baseline").sort_values("seed_fee", ascending=False).head(6).sort_values("clubs_reached").iloc[-1].player == "Neymar")
baseline = t("cascade_baseline", parse_dates=["date"])
from clean import SNAPSHOT
claim("Cascade comparators have full follow-up and exactly one held-out focal sale",
      (baseline.date + pd.Timedelta(days=730)).le(SNAPSHOT).all() and
      baseline.groupby("season").size().eq(10).all() and len(baseline) == ns["baseline_n"] + 1)
sensitivity = t("neymar_did_sensitivity")
sample_n = sensitivity.groupby("sample").n.first()
claim("Neymar sensitivity drops the focal row and compares pre-observed buyers",
      sample_n["exclude Neymar transfer"] == sample_n["baseline"] - 1 and
      sample_n["both restrictions"] == sample_n["buyers in pre-event graph"] - 1 and
      sample_n["buyers in pre-event graph"] < sample_n["baseline"])
es = pd.read_csv(TAB / "cascade_elite_share.csv", index_col=0).iloc[:, 0]
claim("Most of Neymar's cascade money stayed with Big-5 clubs (> 50%), above the baseline median, but < 90th percentile",
      es["neymar_big5_share"] > 0.5 and es["neymar_big5_share"] > es["baseline_median"] and es["neymar_percentile"] < 0.9)
rbn = pd.read_csv(TAB / "record_before_neymar.csv", index_col=0).iloc[:, 0]
claim("Neymar's fee more than doubled the previous record (Pogba)", float(rbn["neymar_multiple"]) > 2 and rbn["player"] == "Paul Pogba")
cv = t("coverage_by_season", index_col=0)
claim("Recorded fees rose from 16/17 to 17/18", cv.loc["17/18", "fees (EUR bn)"] > cv.loc["16/17", "fees (EUR bn)"])
did = t("neymar_did", index_col=0)
claim("Pooled individual distance estimates are inconclusive at the 5% level", (did.p > 0.05).all(), did.p.round(2).tolist())
claim("Placebo elite pairs: observed effect unremarkable (empirical p > 0.1)", float(ns["placebo_p"]) > 0.1)
bm = t("neymar_band_medians", index_col=0)
claim("Median premium rose after 2017 in every distance band", (bm["median_post"] > bm["median_pre"]).all(),
      bm[["median_pre", "median_post"]].round(3).to_dict("index"))
ec = t("elite_core_by_season").set_index("season")
claim("Gini of spending peaks in 2017/18 over the 12 seasons", ec.gini_in.idxmax() == 2017)
claim("Rich-club (top 20) jumps in 2017/18 and falls back in 2018/19",
      ec.loc[2017, "rc20_norm"] > ec.loc[2016, "rc20_norm"] and ec.loc[2018, "rc20_norm"] < ec.loc[2017, "rc20_norm"])

# --- Part B -----------------------------------------------------------------------------------------
ss = pd.read_csv(TAB / "saudi_summary.csv", index_col=0).iloc[:, 0]
claim("First month >= EUR 100m comes in July 2023 (after the PIF takeover, 6 months after Ronaldo)",
      str(ss["first_big_month"]) == "2023-07" and int(float(ss["lag_months_after_ronaldo"])) == 6)
pf = t("saudi_pif4_spending", index_col=0)
claim("The four PIF clubs paid most of the 2023/24 Saudi spending (> 75%) after spending < EUR 20m in 2022/23",
      pf.loc[2023, "pif4_share"] > 0.75 and pf.loc[2022, "pif4_m"] < 20)
claim("The PIF clubs' share falls by 2025/26 (spending spreads to other Saudi clubs)",
      pf.loc[2025, "pif4_share"] < pf.loc[2023, "pif4_share"])
mc = t("saudi_missing_clubs", index_col=0)
claim("Relegated Saudi clubs missing from the set account for < 1% of Saudi spending from 2023/24 on",
      (mc.loc[[2023, 2024, 2025], "missing_share"] < 0.01).all())
lr = t("league_ranks")
r23 = lr[lr.season == 2023].set_index("league")
claim("2023/24: Saudi league 2nd by spending, behind only the Premier League (1st)",
      r23.loc["Saudi Pro League", "spending_rank"] == 2 and r23.loc["Premier League", "spending_rank"] == 1)
sar = lr[lr.league == "Saudi Pro League"].set_index("season")
claim("Saudi betweenness rank stays outside the top 15 in every post-2023 season",
      (sar.loc[[2023, 2024, 2025], "betweenness_rank"] > 15).all(), sar.betweenness_rank.tolist())
fl = t("league_flows_sink_index")
piv = fl.pivot(index="season", columns="league", values="sink_fees")
claim("Saudi sink index above every comparator league in 2023/24-2025/26",
      all(piv.loc[s, "Saudi Pro League"] > piv.loc[s].drop("Saudi Pro League").max() for s in [2023, 2024, 2025]))
ag = t("saudi_ages", index_col=0)
claim("Players leaving Saudi clubs are older than those arriving (2023/24-2025/26)",
      all(ag.loc[s, "median_age_out"] > ag.loc[s, "median_age_in"] for s in ["23/24", "24/25", "25/26"]))
claim("Saudi arrivals are getting younger (23/24 -> 25/26)", ag.loc["25/26", "median_age_in"] < ag.loc["23/24", "median_age_in"])
ow = t("onward_transfer_rates")
o = ow[ow.season == 2023].set_index("league").onward_24m
claim("Saudi onward rate similar to Super Lig (within 5 pts) and above the Premier League",
      abs(o["Saudi Pro League"] - o["Süper Lig"]) < 0.05 and o["Saudi Pro League"] > o["Premier League"])
dc = t("saudi_dependency_top_clubs", index_col=0)
claim("Over a third of income from Saudi clubs for Aston Villa, Liverpool and Porto",
      all(dc.loc[c, "saudi_share"] > 1 / 3 for c in ["Aston Villa", "Liverpool", "Porto"]))
rm = t("saudi_removal", index_col=0)
claim("Removal summary uses equal-sized draws with finite connectivity results",
      (rm["clubs removed"] > 0).all() and (rm["null draws"] == 200).all()
      and rm.loc[["giant_frac", "avg_path"], "z"].notna().all())
ch = t("china_vs_saudi")
_cn = ch[ch.league.str.startswith("China")].set_index("season")
cm = t("saudi_communities", index_col=0)
ims = t("infomap_seed_stability").groupby("window").saudi_in_main_module.agg(["min", "max"])
claim("Infomap: most Saudi clubs share one module before AND after 2023 for every seed (> 60%) -- the basin is not new",
      ims.loc["ronaldo_pre", "min"] > 0.6 and ims.loc["ronaldo_post", "min"] > 0.6)
claim("Infomap: post-2023 Saudi module share is stable across seeds (range < 10 points)",
      ims.loc["ronaldo_post", "max"] - ims.loc["ronaldo_post", "min"] < 0.10)
lvs = t("louvain_seed_stability", index_col=0)
claim("Louvain: >= 90% of Saudi clubs in one community after 2023 for every seed",
      (lvs.saudi_in_main_community >= 0.9).all())
claim("Louvain community membership varies by seed (so the report draws no conclusion about it)",
      lvs.community_size.nunique() > 1)
ln = t("league_network_summary").set_index("window")
claim("League network: Saudi clubs buy from more leagues after the entry",
      ln.loc["after", "saudi_in_links"] > ln.loc["before", "saudi_in_links"])

# --- Part C -----------------------------------------------------------------------------------------
st = t("shock_step_tests")
rk = lambda m, e: int(st[(st.metric == m) & (st.event == e)].rank_of_9.iloc[0])
claim("Ronaldo: share spent outside Big-5 and modularity have the largest step change",
      rk("non_big5_buyer_share", "Ronaldo") == 1 and rk("modularity_x", "Ronaldo") == 1)
claim("Rich-club moved at neither event (rank > 2)", rk("rich_club20_x", "Neymar") > 2 and rk("rich_club20_x", "Ronaldo") > 2)
att = t("saudi_attribution")
def step(col, net):
    y = att[att.network == net].set_index("season")[col]
    return y.loc[[2023, 2024]].mean() - y.loc[[2021, 2022]].mean()
claim("Clustering step keeps most of its size without Saudi clubs (>= 80%)",
      step("clustering_x", "Saudi clubs removed") >= 0.8 * step("clustering_x", "all clubs"))
claim("Excluding Saudi clubs reduces the outside-Big-5 share step ('partly Saudi')",
      step("non_big5_buyer_share", "Saudi clubs removed") < 0.8 * step("non_big5_buyer_share", "all clubs"))
panel = t("shock_metric_panel", index_col=0)
cal = t("shock_calibration", index_col=0)
claim("Date comparisons include nine windows and separate topology counts",
      len(cal) == 9 and cal.loc["17/18", "moved_topology"] == 1 and
      cal.loc["23/24", "moved_topology"] == 2)
ties = t("saudi_tie_turnover", index_col=0)
post = ties.loc["23/24"]
claim("Saudi ties increased on the fixed club set, with some new ties observed again",
      post.ties > ties.loc["22/23", "ties"] and post.new + post["repeat"] == post.ties
      and 0 < post.new_present_next <= post.new)

# --- Robustness and validation ------------------------------------------------------------------------
rb = t("robustness_headlines", index_col=0)
rank_of = lambda s: int(str(s).split("(")[1].rstrip(")"))
_bal_row = "Balanced panel (≥10 seasons)"
claim("Saudi spending rank 2nd-3rd and sink index above 0.96 in every variant, the balanced panel included",
      rb["Saudi spending rank 23/24"].between(2, 3).all() and (rb["Saudi sink index 23/24"] > 0.96).all())
_nb = rb["Ronaldo: non-Big-5 share step (rank/9)"]
claim("Non-Big-5 shift ranks 1st in every variant", _nb.map(rank_of).eq(1).all())
_mr = rb["Ronaldo: modularity step (rank/9)"].map(rank_of)
claim("Modularity step ranks 1st or 2nd in every variant except the balanced panel (5th there)",
      (_mr.drop(_bal_row) <= 2).all() and _mr[_bal_row] == 5, _mr.to_dict())
g = rb["Neymar: Gini step (rank/9)"].map(rank_of)
claim("Neymar Gini step: second at baseline, outside the top two under both coverage controls",
      g["Baseline"] == 2 and g["Tracked clubs only"] > 2 and g[_bal_row] > 2, g.to_dict())
fv = t("fifa_validation", index_col=0)
claim("Dataset totals correlate with FIFA (Pearson r > 0.95)",
      fv.dataset_intl_eur_bn.corr(fv.FIFA_usd_bn) > 0.95)
fs = t("cascade_fee_sensitivity", index_col=0)
claim("Coutinho fee choice changes the Neymar multiplier by < 5%",
      abs(fs.multiplier.iloc[1] / fs.multiplier.iloc[0] - 1) < 0.05)

# optional checks from notebook 07, if it has been run
if (TAB / "bootstrap_saudi.csv").exists():
    bs = t("bootstrap_saudi", index_col=[0, 1])
    claim("Bootstrap: Saudi spending-rank CIs of 2022/23 and 2023/24 do not overlap",
          bs.loc[("23/24", "spending_rank"), "ci_high"] < bs.loc[("22/23", "spending_rank"), "ci_low"])
    claim("Bootstrap: Saudi sink-index CI for 2023/24 lies above 0.9", bs.loc[("23/24", "sink_index"), "ci_low"] > 0.9)
    claim("Bootstrap: Saudi 2023/24 betweenness rank CI stays outside the top 10",
          bs.loc[("23/24", "betweenness_rank"), "ci_low"] > 10)
if (TAB / "did_fake_dates.csv").exists():
    fd = t("did_fake_dates", index_col=0)
    claim("Real-event (2017/18) distance DiD is not significant (p > 0.05)", (fd[fd.real_event].p > 0.05).all())
    sig = fd[~fd.real_event & (fd.p < 0.05)]
    claim("Fake-date DiD: two of the four fake dates give a significant change, both negative",
          list(sig.index) == ["19/20", "21/22"] and (sig.near_post < 0).all(), fd.p.round(3).to_dict())
if (TAB / "null_seed_stability.csv").exists():
    ns2 = t("null_seed_stability")
    rngz = ns2.groupby("season").modularity_z.agg(lambda z: z.max() - z.min())
    claim("Null-model z-scores stable across seed sets (range < 1.5)", (rngz < 1.5).all(), rngz.round(2).to_dict())
if (TAB / "bootstrap_onward.csv").exists():
    bo = t("bootstrap_onward", index_col=0)
    claim("Saudi onward-rate point estimate above the Premier League CI",
          bo.loc["Saudi Pro League", "onward_24m"] > bo.loc["Premier League", "ci_high"])
if (TAB / "cascade_sensitivity.csv").exists():
    cs = t("cascade_sensitivity", index_col=0)
    claim("Neymar cascade not exceptional under any cascade rule (percentile < 95%)", (cs.percentile_reach < 0.95).all(),
          cs.percentile_reach.round(2).to_dict())
    _bm = t("cascade_baseline"); _nm = _bm[(_bm.player == "Neymar") & (_bm.season == 2017)].index[0]
    claim("4.1: by money traced only two of the 99 other sales rank above Neymar's for their size, but under other rules he ranks from the 34th percentile",
          (_bm.drop(_nm).resid_money > _bm.resid_money[_nm]).sum() == 2 and len(_bm) == 100
          and abs(cs.percentile_money.iloc[0] - 97 / 99) < 1e-9 and cs.percentile_money.max() == cs.percentile_money.iloc[0]
          and round(100 * cs.percentile_money.min()) == 34, cs.percentile_money.round(2).to_dict())

# --- Claims added in the final review ------------------------------------------------------------------
ow23 = t("onward_transfer_rates").query("season == 2023").set_index("league").onward_24m
claim("Saudi 2023/24 arrivals leave more often than Premier League ones, about as often as Super Lig ones",
      ow23["Saudi Pro League"] > ow23["Premier League"] and abs(ow23["Saudi Pro League"] - ow23["Süper Lig"]) <= 0.05,
      ow23.round(3).to_dict())
spf = t("saudi_player_flows").iloc[0]
claim("Players leave Saudi clubs mostly for free (< 20% of departures carry a fee)",
      spf.players_out_with_fee / spf.players_out < 0.2, f"{spf.players_out_with_fee}/{spf.players_out}")
claim("Almost no money comes back (fees out < 10% of fees in, 2023/24-2025/26)",
      spf.fees_out_eur_m < 0.1 * spf.fees_in_eur_m, f"{spf.fees_out_eur_m:.0f} vs {spf.fees_in_eur_m:.0f}")
claim("More players arrive than leave (arrivals > 2 x departures)", spf.players_in > 2 * spf.players_out)
claim("The club table spans 32 first divisions", clubs_t.league.nunique() == 32)
lr = t("league_ranks")
claim("32 tracked leagues are ranked in 2022/23 and 2023/24",
      (lr[lr.season.isin([2022, 2023])].n_leagues == 32).all())
fdd = t("did_fake_dates")
_real = fdd[fdd.real_event].iloc[0]
claim("The DiD interval rules out a large near-shock effect (upper bound < 0.25 log points)", _real.ci_high < 0.25,
      round(_real.ci_high, 3))
claim("Near-shock DiD estimate is not significant (p > 0.1)", _real.p > 0.1)

es_ = t("neymar_event_study").set_index(["season", "band"])
claim("Event study: no estimate after the shock is significantly above zero; the only near estimate that differs is 2019/20, below zero",
      (es_.loc[[(y, b) for y in (2017, 2018, 2019) for b in ("near", "mid")], "lo"] < 0).all()
      and [y for y in (2014, 2015, 2017, 2018, 2019) if not es_.loc[(y, "near"), "lo"] < 0 < es_.loc[(y, "near"), "hi"]] == [2019] and es_.loc[(2019, "near"), "hi"] < 0)
lr_ = t("league_ranks").query("league == 'Saudi Pro League'").set_index("season")
claim("Saudi rises much less by player-flow PageRank (rank > 10) than by spending (rank 2) in 2023/24",
      lr_.loc[2023, "spending_rank"] == 2 and lr_.loc[2023, "pagerank_rank"] > 10)
tt_ = t("saudi_tie_turnover").set_index("season")
claim("Almost none of the new 2023/24 Saudi links recurred (< 5%), and few did before the surge either (< 15%)",
      tt_.loc["23/24", "new_present_next"] / tt_.loc["23/24", "new"] < 0.05
      and tt_.loc["22/23", "new_present_next"] / tt_.loc["22/23", "new"] < 0.15)
rm_ = t("saudi_removal", index_col=0)
claim("Removing Saudi clubs shrinks the giant component no more than matched random removals",
      rm_.loc["giant_frac", "Saudi removed"] >= rm_.loc["giant_frac", "null mean (matched)"])

lr2 = t("league_ranks").query("league == 'Saudi Pro League'").set_index("season")
claim("Saudi betweenness rank is in the bottom half (> n/2) in every post-2023 season",
      all(lr2.loc[y, "betweenness_rank"] > lr2.loc[y, "n_leagues"] / 2 for y in (2023, 2024, 2025)))

ws_ = t("rich_club_weighted_steps").set_index(["metric", "event"])
wrc_ = t("rich_club_weighted", index_col=0)
claim("Weighted rich club (top 50) above 1 in every season, with and without Saudi clubs",
      (wrc_[["rho_w50_all", "rho_w50_no_saudi"]] > 1).all().all())
claim("Weighted rich club rose around the Saudi date, but the rise began in 2022/23 and is about three quarters as large without Saudi clubs",
      wrc_.loc[2022, "rho_w50_all"] > wrc_.loc[[2020, 2021], "rho_w50_all"].max()
      and 0.7 < (wrc_.rho_w50_no_saudi[[2023, 2024]].mean() - wrc_.rho_w50_no_saudi[[2021, 2022]].mean())
      / (wrc_.rho_w50_all[[2023, 2024]].mean() - wrc_.rho_w50_all[[2021, 2022]].mean()) < 0.8)
cal_ = t("shock_calibration", index_col=0)
td_ = t("step_top_date_attribution")
claim("The date with most topology moves is 22/23; each of its steps keeps its sign and >= 70% of its size without Saudi clubs",
      cal_.moved_topology.idxmax() == "22/23" and (td_.date == "22/23").all()
      and all(r["all clubs"] * r["Saudi clubs removed"] > 0
              and abs(r["Saudi clubs removed"]) >= 0.7 * abs(r["all clubs"]) for _, r in td_.iterrows()))
pm_ = t("metric_panels").query("network == 'baseline'").set_index("season")
claim("The COVID season 2020/21 has the longest average path of 2019/20-2025/26",
      pm_.loc[2019:2025, "avg_path_raw"].idxmax() == 2020)
pif_ = t("saudi_pif4_spending").set_index("season")
ln_ = t("league_network_summary").set_index("window")
claim("Saudi clubs paid >= EUR1m to most (but not almost all) league nodes after the surge",
      0.5 < ln_.loc["after", "saudi_in_links"] / ln_.loc["after", "league_nodes"] < 0.8)
lr_ = t("league_ranks"); sr_ = lr_[lr_.league == "Saudi Pro League"].set_index("season").spending_rank
claim("Saudi spending rank 2023/24 is better than in every season 2019/20-2022/23 (abstract)",
      sr_.loc[2023] < sr_.loc[2019:2022].min(), sr_.to_dict())
rb_ = t("robustness_headlines", index_col=0)


claim("Neymar multiplier stays close to baseline (within 9%) in every variant",
      (abs(rb_["Neymar cascade: multiplier"] / rb_.loc["Baseline", "Neymar cascade: multiplier"] - 1) < 0.09).all())

sg_ = t("significance_check")
claim("Exactly two changes pass the robustness rule: clustering at Neymar's date and the Saudi-date share spent outside the Big-5",
      set(map(tuple, sg_[sg_.significant][["event", "metric"]].values)) ==
      {("Ronaldo", "non_big5_buyer_share"), ("Neymar", "clustering_x")})
_pan = t("metric_panels").set_index(["network", "season"])
_chg = lambda n, m, d=2023: _pan.loc[n, m][[d, d + 1]].mean() / _pan.loc[n, m][[d - 2, d - 1]].mean() - 1
claim("The panel used by every notebook has 1,000 randomisations (N_NULL) and all five networks",
      "N_NULL, N_NULL_MOVEMENT = 1000, 200" in (TAB.parent / "src" / "panel.py").read_text()
      and set(t("metric_panels").network) == {"baseline", "tracked", "balanced", "balanced_saudi", "no_saudi"})
claim("Gini step at Neymar is below 5% (fails the size test)",
      abs(sg_.set_index(["event", "metric"]).loc[("Neymar", "gini_spending"), "pct_change"]) < 0.05)
ga_ = t("giant_saudi_attribution").set_index("network")
claim("Giant-component rise at the Saudi date is as large without Saudi clubs (not a Saudi effect)",
      ga_.loc["Saudi clubs removed", "pct_change"] >= 0.9 * ga_.loc["all clubs", "pct_change"])

rcs_ = t("rich_club_summary").set_index("window")
_lv = t("saudi_communities").set_index("window").lv_saudi_in_main_module
claim("4.2: most Saudi clubs already shared a community before the surge (Infomap at least 70%, Louvain at least 85%), all after it",
      _lv.ronaldo_pre >= 0.85 and _lv.ronaldo_post == 1 and t("saudi_communities").set_index("window").im_saudi_in_main_module["ronaldo_pre"] >= 0.7
      and t("saudi_communities").set_index("window").im_saudi_in_main_module["ronaldo_post"] == 1)
rc_ = t("rich_club_spectrum")
claim("Rich club present before and after both events (rho > 1 for the top 50 and top 100 clubs)",
      (rcs_[["rho_top50", "rho_top100"]] > 1).all().all())
claim("Rich-club rho at 50 and 100 clubs changes by less than 7% at both events",
      all(abs(rcs_.loc[b, f"rho_top{n}"] / rcs_.loc[a, f"rho_top{n}"] - 1) < 0.07
          for a, b in [("neymar_pre", "neymar_post"), ("ronaldo_pre", "ronaldo_post")] for n in (50, 100)))
claim("No Saudi club among the 100 best-connected clubs after the surge",
      rcs_.loc["ronaldo_post", "saudi_top100"] == 0 and rcs_.loc["ronaldo_post", "saudi_top200"] > 0)
cal_ = t("shock_calibration", index_col=0); cl_ = t("shock_classification").set_index(["event", "kind"])
# --- why a sink: resale model (notebook 08) --------------------------------------------------------------
rm_ = t("saudi_resale_model").set_index(["basis", "model"])
for b_ in ("purchases", "departures"):
    f_, a_, g_ = rm_.loc[(b_, "full")], rm_.loc[(b_, "market average")], rm_.loc[(b_, "age")]
    claim(f"Resale model ({b_}): Saudi clubs below the market null (observed < expected interval, p < 0.05)",
          f_.observed < f_.expected_lo and f_.p_null < 0.05, f_[["observed", "expected_lo", "p_null"]].to_dict())
    claim(f"Resale model ({b_}): age explains part of the gap (average > age-only > observed)",
          a_.expected > g_.expected > g_.observed)
    claim(f"Resale model ({b_}): Saudi clubs resell under half the market rate for comparable players",
          f_.observed / f_.expected < 0.5)
    claim(f"Resale model ({b_}): Saudi players are older than the market's (median age)",
          f_.median_age_saudi > f_.median_age_market + 3)
claim("Resale model: the Saudi departures are those of the player-flow table (at most one lacks the model's inputs), and the fee counts agree",
      0 <= t("saudi_player_flows").players_out.iloc[0] - rm_.loc[("departures", "full"), "n"] <= 1
      and rm_.loc[("departures", "full"), "observed"] == t("saudi_player_flows").players_out_with_fee.iloc[0])

# --- temporal network (notebook 09) ------------------------------------------------------------------
tsr_ = t("temporal_reach_seasons")
tb_ = tsr_[(tsr_.net == "baseline") & (tsr_.variant == "all")]
tmo_, tpl_ = tb_[tb_.direction == "money"], tb_[tb_.direction == "player"]
claim("Temporal reach is far below static reach in every season (under a tenth)",
      (tb_.t_reach < tb_.s_reach / 10).all())
claim("Money reaches further than with shuffled dates in every season; players less far in most",
      (tmo_.z_reach > 0).all() and (tpl_.z_reach < 0).sum() >= 9)
tst_ = t("temporal_reach_steps").set_index(["direction", "variant", "metric", "event"])
claim("Neymar: temporal reach step not among the two largest (raw and z, both directions)",
      all(tst_.loc[(d, "all", m, "Neymar"), "rank"] > 2 for d in ("money", "player") for m in ("t_reach", "z_reach")))
claim("Saudi date: raw temporal reach step ranks <= 2 on all clubs, tracked and balanced (both directions)",
      all(max(tst_.loc[(d, "all", "t_reach", "Ronaldo"), ["rank", "rank_tracked", "rank_balanced"]]) <= 2
          for d in ("money", "player")))
claim("Saudi date: reachability z step fails the test (money rank > 2; player > 2 under coverage controls)",
      tst_.loc[("money", "all", "z_reach", "Ronaldo"), "rank"] > 2
      and min(tst_.loc[("player", "all", "z_reach", "Ronaldo"), ["rank_tracked", "rank_balanced"]]) > 2)
claim("Saudi date: static reach rose too",
      tmo_.set_index("season").s_reach.loc[[2023, 2024]].mean() > tmo_.set_index("season").s_reach.loc[[2021, 2022]].mean() * 1.2)
claim("Saudi date: reach rise almost as large without Saudi clubs (at least 85%)",
      all(tst_.loc[(d, "nonsa_without", "t_reach", "Ronaldo"), "pct_change_reach"]
          >= 0.85 * tst_.loc[(d, "all", "t_reach", "Ronaldo"), "pct_change_reach"] for d in ("money", "player")))
_zd = tst_.xs(("money", "all", "z_reach"), level=[0, 1, 2])
claim("Largest money-direction z step comes before the Saudi money (2022/23)",
      _zd.loc["date_2022", "rank"] == 1)
ti_ = t("temporal_saudi_intermediary")
claim("Removing Saudi clubs cuts reach between other clubs less than every matched draw, every season and direction",
      (ti_.share_null_above == 1).all() and (ti_.loss_saudi < ti_.loss_null_lo).all())

# --- sensitivity to window choices (notebook 11) -------------------------------------------------------
sw_ = t("sensitivity_step_width")
_sw = sw_.set_index(["k", "metric", "date"])
_ev = lambda k: set(map(tuple, sw_[(sw_.k == k) & sw_.passes & sw_.date.isin([2017, 2023])][["metric", "date"]].values))
_sg = t("significance_check")
claim("Two-season windows reproduce the robust changes at the event dates (Table sig)",
      _ev(2) == {(m, {"Neymar": 2017, "Ronaldo": 2023}[e]) for m, e in _sg[_sg.significant][["metric", "event"]].values})
claim("Other windows: the outside-Big-5 share is the largest step on every set of clubs with one, two and three seasons; clustering passes only with two",
      all((_sw.loc[(k, "non_big5_buyer_share", 2023), ["rank_baseline", "rank_tracked", "rank_balanced"]] == 1).all() for k in (1, 2, 3))
      and [bool(_sw.loc[(k, "clustering_x", 2017), "passes"]) for k in (1, 2, 3)] == [False, True, False])
_kp = lambda k, d: sorted(sw_.query("k == @k and passes and date == @d").metric)
claim("App. A: what passes at the two dates with one- and three-season windows",
      _kp(1, 2017) == [] and _kp(1, 2023) == ["non_big5_buyer_share"] and _kp(3, 2017) == ["log_fees"]
      and _kp(3, 2023) == sorted(["non_big5_buyer_share", "log_fees", "top20_buyer_share"]))
from panel import load_panels as _lp
_rt = t("rule_thresholds")
_rs2 = lambda c, z, k: set(map(tuple, _rt[(_rt.control == c) & (_rt["size"] == z) & (_rt.top == k)][["event", "metric"]].values))
_two = {("Neymar", "clustering_x"), ("Ronaldo", "non_big5_buyer_share")}
claim("Cut-offs: at 2.5%, 5% and 10% with the top-two rule the same two changes pass",
      all(_rs2(c, z, 2) == _two for c in ("balanced",) for z in (0.025, 0.05, 0.1)))
claim("Cut-offs: only the largest step: the share spent outside the Big-5 passes, clustering does not",
      _rs2("balanced", 0.05, 1) == _rs2("balanced_saudi", 0.05, 1) == {("Ronaldo", "non_big5_buyer_share")})
from panel import load_panels as _lp, step_rank as _srk
_ov = t("overlap_dates")
claim("Overlapping dates: against the four dates sharing no season with the event, only the two robust changes are at least 5% and the largest everywhere",
      set(map(tuple, _ov[_ov.largest_everywhere][["event", "metric"]].values)) == _two)
_cb = {n: P_ for n, P_ in _lp().items() if n in ("baseline", "tracked", "balanced")}
_cv = lambda P_, m: [P_[m].loc[y].mean() for y in ([2018, 2019], [2020, 2021], [2022, 2023])]
claim("4.3: paths lengthened in the COVID seasons and then shortened on every set of clubs",
      all(a < b > c for a, b, c in (_cv(P_, "avg_path_raw") for P_ in _cb.values())))
claim("4.3: 2022/23: more mixing by size passes on every set of clubs, with and without the Saudi clubs, and ends further from the pre-COVID level than the COVID seasons were",
      all(_srk(P_.assortativity_x, 2022)[1] <= 2 for P_ in (*_cb.values(), _lp()["no_saudi"]))
      and abs(_cv(_cb["baseline"], "assortativity_x")[2] - _cv(_cb["baseline"], "assortativity_x")[0]) > 2 * abs(_cv(_cb["baseline"], "assortativity_x")[1] - _cv(_cb["baseline"], "assortativity_x")[0]))
_s22 = lambda c: _srk(_cb["baseline"][c], 2022)[0]
claim("4.3: 2022/23: random networks with the same degrees show all of the shortening of paths and about half of the growth of the main group, whose excess is under 5%",
      _s22("avg_path_null_mean") <= _s22("avg_path_raw") < 0 and 0.4 < _s22("giant_frac_null_mean") / _s22("giant_frac_raw") < 0.6
      and _s22("giant_frac_x") / _cb["baseline"].giant_frac_raw.loc[2020:2021].mean() < 0.05)
_lb = t("league_ranks"); _lbs = _lb[_lb.league == "Saudi Pro League"].set_index("season")
claim("Saudi betweenness rank also stays in the bottom half when only leagues are counted, 2023/24-2025/26",
      (_lbs.betweenness_rank_leagues_only[[2023, 2024, 2025]] > 16).all())
_lbp = _lb[_lb.league == "Premier League"].set_index("season")
claim("Premier League: fewer single-link clubs but as many partners after 2022/23",
      _lbp.single_link_clubs[2025] < 0.5 * _lbp.single_link_clubs[2022] and abs(_lbp.partners[2025] - _lbp.partners[2022]) <= 3)
_us = t("unit_sensitivity").set_index(["unit", "event", "metric"])
claim("Units: in z-scores and euros total fees also pass at the Saudi date (second everywhere); in logs they fail on the balanced panel only; clustering passes at Neymar's date in both",
      (_us.loc[("grows with the market", "Ronaldo", "log_fees"), ["rank_baseline", "rank_tracked", "rank_balanced"]] == 2).all()
      and not _us.loc[("fair", "Ronaldo", "log_fees"), "passes"] and _us.loc[("fair", "Ronaldo", "log_fees"), "rank_baseline"] == 2
      and all(_us.loc[(u, "Neymar", "clustering_x"), "passes"] for u in ("fair", "grows with the market"))
      and not any(_us.loc[(u, "Ronaldo", "clustering_x"), "passes"] for u in ("fair", "grows with the market")))
from panel import load_panels as _lp, step_rank as _srk
_bs = _lp()["balanced_saudi"]
claim("Adding the Saudi clubs to the fixed panel does not rescue modularity or the giant component",
      all(_srk(_bs[m], 2023)[1] > 2 for m in ("modularity_x", "giant_frac_x")))
_pb = _lp()["baseline"]
claim("Clustering did not stay up: in 2020/21 it was below every season before Neymar's transfer",
      _pb.clustering_raw[2020] < _pb.clustering_raw.loc[:2016].min())
claim("Closed triangles: more clubs were in one in 2017/18 than in the season before", t("triangles").set_index("season").clubs_in_triangle.loc[[2016, 2017]].is_monotonic_increasing)
claim("The share spent outside the Big-5 has stayed up: 2023/24-2025/26 all above every earlier season",
      _pb.non_big5_buyer_share.loc[2023:].min() > _pb.non_big5_buyer_share.loc[:2022].max())
_ns = _lp()["no_saudi"].non_big5_buyer_share
claim("4.3: without Saudi clubs the rise in the share spent outside the Big-5 at the Saudi date is larger than at any earlier date",
      _srk(_ns, 2023)[0] > max(_srk(_ns, d)[0] for d in range(2016, 2023)))
claim("4.3: clustering in 2024/25 was about as high as in Neymar's two seasons (within 0.2 points)",
      abs(_pb.clustering_raw[2024] - _pb.clustering_raw.loc[2017:2018].mean()) < 0.002)
_pl = t("neymar_placebo_coefs").iloc[:, -1]
claim("4.1: almost all other pairs of top clubs give higher estimates (> 95%)",
      (_pl > float(t("neymar_summary", index_col=0).loc["did_obs"].iloc[0])).mean() > 0.95)
_wr = t("rich_club_weighted_steps").set_index(["metric", "event"])
claim("App. D: the weighted rich club's step at the Saudi date is the largest of the nine", _wr.loc[("rho_w50_all", "Ronaldo"), "rank_of_9"] == 1)
_tz = t("temporal_reach_seasons").query("net == 'baseline' and direction == 'money'").set_index(["variant", "season"]).z_reach
claim("Figure A5: money reachability peaks in 2023/24 with and without the Saudi clubs",
      _tz["all"].idxmax() == 2023 and _tz["nonsa_without"].idxmax() == 2023)
claim("4.3: the top-20 share at the Saudi date misses by one rank on the fixed panel; the modularity step is under 5%",
      _sg.set_index(["metric", "event"]).loc[("top20_buyer_share", "Ronaldo"), "rank_balanced"] == 3
      and 0.04 < _sg.set_index(["metric", "event"]).loc[("modularity_x", "Ronaldo"), "pct_change"] < 0.05)
_uf = t("undisclosed_fees").iloc[0]
claim("Undisclosed fees: Saudi leavers split into fee, free and undisclosed; without the undisclosed the shortfall in departures stays clear, "
      "and the worst case for purchases does not",
      _uf.saudi_out_fee + _uf.saudi_out_free + _uf.saudi_out_blank == _uf.saudi_out == t("saudi_player_flows").players_out.iloc[0] and _uf.known_p < 0.001
      and _uf.known_obs == _uf.saudi_out_fee and _uf.worst_p > 0.05)
_cal = t("shock_calibration", index_col=0)
_r2 = sw_.query("k == 2 and passes")
claim("4.2 and Appendix C: 163 departures by 162 players, 78 undisclosed; the model leaves out one, and 16 hidden sales would make its shortfall unclear",
      _uf.saudi_out == 163 and _uf.saudi_out_players == 162 and _uf.saudi_out_blank == 78 and _uf.dep_hidden_sales == 16
      and _uf.dep_hidden_p > 0.05 and _uf.dep_hidden_sales < _uf.dep_blank
      and t("saudi_resale_model").set_index(["basis", "model"]).n[("departures", "full")] == _uf.saudi_out - 1)
_tim = t("temporal_saudi_intermediary").query("direction == 'money'")
claim("4.2: without the Saudi clubs money's paths between other clubs fall by less than for any matched draw, in all three seasons",
      len(_tim) == 3 and (_tim.loss_saudi < _tim.loss_null_lo).all() and (_tim.share_null_above == 1).all())
_hst = t("history_steps").set_index(["run", "event", "metric"]).loc[("before", "Neymar", "reciprocity_x")]
claim("Abstract, 4.5: two-way trading doubled and passed at Neymar's date in the main dataset alone, and fails with the missing players added",
      _hst.pct > 1 and _hst.robust and not t("history_steps").set_index(["run", "event", "metric"]).loc[("main", "Neymar", "reciprocity_x")].robust)

claim("4.3: seven metrics move at the two events, one robust at each; an average date has about three moves and one robust change",
      _cal.loc["17/18", "moved_total"] + _cal.loc["23/24", "moved_total"] == 7 and round(_cal.moved_total.mean()) == 3
      and _r2.groupby("date").size().loc[[2017, 2023]].tolist() == [1, 1] and round(len(_r2) / 9) == 1)
claim("4.3: at 2022/23 one topology change is robust: more mixing by size",
      {(m, _sw.loc[(2, m, 2022), "pct_change"] > 0) for m in _r2.query("date == 2022 and kind == 'topology'").metric} == {("assortativity_x", True)})
_eq = t("equal_links").set_index(["metric", "date"])
_two_c = ("clustering_x", "transitivity_x")
_rk3 = lambda m, y, nets=("baseline", "tracked", "balanced"): max(_srk(_lp()[n][m], y)[1] for n in nets)
claim("4.3, Table clust: transitivity passes at the Saudi date, with and without the Saudi clubs, and falls slightly at Neymar's date",
      _rk3("transitivity_x", 2023) <= 2 and _rk3("transitivity_x", 2023, ("no_saudi",)) <= 2 and _srk(_lp()["baseline"].transitivity_x, 2017)[0] < 0
      and _srk(_lp()["baseline"].transitivity_x, 2023)[0] / _lp()["baseline"].transitivity_raw.loc[2021:2022].mean() >= 0.05)
claim("4.3, Table clust: with equal numbers of links neither measure of clustering passes at either date",
      not any(_eq.loc[(m, y), "passes"] for m in _two_c for y in (2017, 2023)))
claim("4.3, App. A: with equal numbers of links no topology metric passes at either event; at 2022/23 assortativity is first on all clubs but outside the top two on both fixed sets, and two-way trading falls robustly",
      not t("equal_links").query("date in (2017, 2023)").passes.any() and _eq.loc[("assortativity_x", 2022), "rank_baseline"] == 1
      and _eq.loc[("assortativity_x", 2022), ["rank_tracked", "rank_balanced"]].min() > 2
      and _eq.xs(2022, level="date").query("passes").index.tolist() == ["reciprocity_x"] and _eq.loc[("reciprocity_x", 2022), "pct"] < 0)
_es = t("equal_links_seasons").query("network == 'baseline'").set_index("season")
_p = _es.links / _lp()["baseline"].links
claim("App. A: keeping a random share of the links scales two-way trading and clustering by about that share, and this alone gives most of the 2022/23 fall in two-way trading",
      all(abs(_es[m].mean() / (_p * _lp()["baseline"][m]).mean() - 1) < 0.15 for m in ("reciprocity_x", "transitivity_x", "clustering_x"))
      and 0.8 < _srk(_p * _lp()["baseline"].reciprocity_x, 2022)[0] / _srk(_es.reciprocity_x, 2022)[0] < 1.2)
_pct = lambda m, y: abs(_srk(_lp()["baseline"][m], y)[0] / _lp()["baseline"][m.replace("_x", "_raw") if m.endswith("_x") else m].loc[y - 2:y - 1].mean())
claim("App. A: path length, giant component, modularity and the Gini never move by 5% at any date",
      all(_pct(m, y) < 0.05 for m in ("avg_path_x", "giant_frac_x", "modularity_x", "gini_spending") for y in range(2016, 2025)))
claim("App. A: links more than doubled over the study", _pb.links[2025] > 2 * _pb.links[2014])
_rr = t("rule_rate").set_index("null")
claim("4.3: in random orders of the seasons about two dates in three have at least one robust change",
      _rr.loc[["changes", "levels"], "any_at_a_date"].between(0.6, 0.7).all())

tws_ = t("temporal_window_series")
_tb = tws_[(tws_.net == "baseline") & (tws_.direction == "money")]
_sh = (_tb.z_reach > 0).groupby(_tb.scheme).mean()
claim("Money reaches further than shuffled dates in at least two thirds of the windows of every cut but calendar years, where it is about half",
      (_sh.drop("calendar") >= 0.66).all() and 0.4 < _sh["calendar"] < 0.6)
twst_ = t("temporal_window_steps")
claim("Other cuts of time: no reachability step against shuffled dates passes the test at either event",
      not twst_[twst_.metric == "z_reach"].significant.any() and len(twst_[twst_.metric == "z_reach"]) == 16)
twsa_ = t("temporal_window_saudi")
claim("Other cuts of time: removing Saudi clubs cuts reach no more than any matched draw, in every case",
      (twsa_.share_null_above == 1).all())

# --- other blockbusters (notebook 12) ------------------------------------------------------------------
from scipy.stats import spearmanr
att_ = t("blockbuster_attention").dropna(subset=["peak_excess"])
bc_ = t("blockbuster_cases")
_key = lambda d: list(zip(d.player, d.season))
_pd = att_[att_.fee_m > 0]
_rho, _rp = spearmanr(_pd.fee_m, _pd.peak_excess)
claim("Among paid moves attention rises with the fee (Spearman rho > 0, p < 0.05)", _rho > 0 and _rp < 0.05, f"{_rho:.2f}")
_t10 = att_.nlargest(10, "peak_excess")
claim("Several of the ten most-viewed moves were free (>= 3), and the most-viewed is Ronaldo to Man Utd 2021 at EUR 17m",
      (_t10.fee_m == 0).sum() >= 3 and _key(_t10.head(1)) == [("Cristiano Ronaldo", 2021)] and _t10.fee_m.iloc[0] == 17)
_pool = att_[~att_.season.isin([2017, 2022, 2023]) & ~((att_.player == "Kylian Mbappé") & (att_.season == 2018))]
claim("The cases are Neymar and the four most-viewed moves outside 2017/18 and 2022/23-2023/24 (Mbappé 2018 excluded)",
      _key(bc_) == [("Neymar", 2017)] + _key(_pool.nlargest(4, "peak_excess")))
_m18 = att_[(att_.player == "Kylian Mbappé") & (att_.season == 2018)]
claim("Mbappé's 2018 entry is the permanent registration of 1 July 2018 (announced as a loan in Aug 2017)",
      len(_m18) == 1 and str(_m18.date.iloc[0])[:10] == "2018-07-01")
_ney_v = bc_[bc_.player == "Neymar"].peak_excess.iloc[0]
claim("Ronaldo's 2021 return drew more extra views than Neymar's record transfer",
      bc_[(bc_.player == "Cristiano Ronaldo") & (bc_.season == 2021)].peak_excess.iloc[0] > _ney_v)
_low = bc_[bc_.player.isin(["Lionel Messi", "Kylian Mbappé"])].peak_excess.min()
claim("Free moves of Messi and Mbappé drew more attention than almost any fee (at most 5 of the paid moves above the lower one)",
      (_pd.peak_excess > _low).sum() <= 5, int((_pd.peak_excess > _low).sum()))
_oth4 = bc_[bc_.player != "Neymar"]
claim("No case raised prices near its clubs: no positive near-coefficient with placebo p < 0.10",
      not ((bc_.did_near > 0) & (bc_.did_placebo_p < 0.10)).any())
_three = bc_[bc_.player.isin(["Cristiano Ronaldo", "Kylian Mbappé"])]
claim("Around Ronaldo's two moves and Mbappé's, near premiums fell by about 0.1 log points or less, "
      "well within the placebo range (p > 0.4)", (_three.did_near.between(-0.12, 0) & (_three.did_placebo_p > 0.4)).all())
_me = bc_[bc_.player == "Lionel Messi"].iloc[0]
claim("Around Messi's move near premiums fell (95% interval below 0), at the margin of the placebo test (0.03 <= p <= 0.10)",
      _me.did_near_hi < 0 and 0.03 <= _me.did_placebo_p <= 0.10)
_rj = bc_[(bc_.player == "Cristiano Ronaldo") & (bc_.season == 2018)].iloc[0]
claim("Two steps from Juventus and Real Madrid premiums fell after Ronaldo's move (negative, placebo p < 0.10)",
      _rj.did_mid < 0 and _rj.did_placebo_mid_p < 0.10)
_pv = bc_[["did_placebo_p", "did_placebo_mid_p"]].to_numpy()
_cf = bc_[["did_near", "did_mid"]].to_numpy()
claim("Of the 10 distance coefficients, 2 have placebo p < 0.10 (chance would give about one), and neither is a rise",
      _pv.size == 10 and (_pv < 0.10).sum() == 2 and (_cf[_pv < 0.10] < 0).all())
claim("Neymar's case estimate differs only slightly from the Section 4.1 estimate (|diff| < 0.01)",
      abs(bc_[bc_.player == "Neymar"].did_near.iloc[0] - t("neymar_did").iloc[0].coef) < 0.01)
claim("Ronaldo to Juventus reached fewer clubs, relative to comparable sales, than Neymar's fee",
      _rj.reach_pctile < bc_[bc_.player == "Neymar"].reach_pctile.iloc[0])
claim("Appendix E: no robust change in 2018/19, three in 2021/22 (premiums, Big-5 receipts, two-way trading) and one in 2024/25 (top-20 share)",
      _oth4.groupby("season").n_pass.first().to_dict() == {2018: 0, 2021: 3, 2024: 1}
      and _oth4[_oth4.season == 2021].passes.iloc[0] == "median_log_premium; big5_seller_share; reciprocity_x"
      and _oth4[_oth4.season == 2024].passes.iloc[0] == "top20_buyer_share")
_b5 = sw_[(sw_.k == 2) & (sw_.metric == "big5_seller_share") & (sw_.date == 2021)].iloc[0]
_sp = t("shock_metric_panel")
_tot21 = _sp[_sp.season == 2021].total_fees_bn.iloc[0] if "season" in _sp.columns else np.nan
_fees21 = bc_[bc_.season == 2021].fee_m.sum()
claim("2021/22: the Big-5 share of fees received fell and passes; Messi's and Ronaldo's moves carried EUR 17m, under 1% of the season's fees",
      _b5.passes and _b5["pct_change"] < 0 and _fees21 == 17 and _fees21 / (1000 * _tot21) < 0.01, f"{_tot21}")
bfc_ = t("blockbuster_fact_check")
_fc_fees = dict(zip(["RonJuv", "RonUtd", "Messi", "MbaRm"], bfc_.dataset_eur_m))
claim("Case fees in the case table equal the press-checked dataset values",
      [bc_[(bc_.player == p_) & (bc_.season == s_)].fee_m.iloc[0] for p_, s_ in
       [("Cristiano Ronaldo", 2018), ("Cristiano Ronaldo", 2021), ("Lionel Messi", 2021), ("Kylian Mbappé", 2024)]]
      == list(bfc_.dataset_eur_m))

# --- removal simulation (notebook 10) ----------------------------------------------------------------
ats_ = t("attack_seasons")
ab_ = ats_[ats_.variant == "baseline"].set_index("season")
claim("Removing the highest-degree clubs breaks the network far sooner than random removal (R under half, every season)",
      (ab_.R_attack < ab_.R_failure / 2).all())
claim("2023/24: removing the top fifth by degree leaves under half the share a random fifth leaves",
      ab_.loc[2023, "giant_attack_fifth"] < ab_.loc[2023, "giant_failure_fifth"] / 2)
claim("Assortativity beyond chance rose at the 2022/23 date (in line with greater robustness to hub removal)",
      t("step_top_date_attribution").set_index("metric").loc["assortativity_x", "all clubs"] > 0)
ast_ = t("attack_steps").set_index(["metric", "variant", "event"])
_ra, _za = ast_.loc[("R_attack", "baseline", "Ronaldo")], ast_.loc[("z_R", "baseline", "Ronaldo")]
claim("Saudi date: the attack-robustness z step ranks 2 on all clubs, but > 2 on tracked clubs and the balanced panel",
      _za["rank"] == 2 and min(_za[["rank_tracked", "rank_balanced"]]) > 2)
_w = lambda y, a, b: y.loc[[a, b]].mean()
_xa = ast_.loc[("R_x", "baseline", "Ronaldo")]
claim("Hub removal in excess units: neither event robust; the largest step is at 2022/23, with and without Saudi clubs",
      not _xa["significant"] and _xa["rank"] > 2 and not ast_.loc[("R_x", "baseline", "Neymar"), "significant"]
      and all(ast_.loc[("R_x", v, "date_2022"), "rank"] == 1 for v in ("baseline", "baseline_nosa")))
_hub = t("positive_control_hub").groupby("f").new_metric_flagged.max()
claim("Planted Saudi hubs: the network-wide measures miss most of them at every size", (_hub < 0.5).all())
_mx = t("partners").query("layer == 'paid'").set_index(["network", "date"]).rank_mixing
claim("League pairs: the shift is not among the two largest at Neymar's date, nor on tracked or fixed clubs at the Saudi date",
      _mx[("baseline", 2017)] > 2 and _mx[("tracked", 2023)] > 2 and _mx[("balanced", 2023)] > 2)
claim("The joint statistic adds absolute standardised steps",
      "np.abs(nl) / sd" in (TAB.parent / "src" / "steptest.py").read_text())
_pq = t("exposed_pre_controls").set_index(["event", "outcome"])
claim("Partners kept: with pre-event controls only, both differences stay within chance and below one point",
      all(_pq.loc[(e, "kept"), "ci_low"] < 0 < _pq.loc[(e, "kept"), "ci_high"] and abs(_pq.loc[(e, "kept"), "effect"]) < 0.01
          for e in ("Neymar", "Saudi")))
_iw = t("exposed_interval_check").set_index(["event", "outcome"]).ratio
claim("Kept partners: placebo sales vary more than the standard errors imply (Neymar), matched groups do not (Saudi)",
      _iw[("Neymar", "kept")] > 1.2 and _iw[("Saudi", "kept")] < 1)
claim("Kept partners: both intervals still include zero when widened by the placebo ratio",
      all(abs(_xe.effect) < _iw[(e, "kept")] * (_xe.ci_high - _xe.ci_low) / 2
          for e, d in (("Neymar", 2017), ("Saudi", 2023))
          for _xe in [t("exposed_clubs").set_index(["event", "date", "outcome"]).loc[(e, d, "kept")]]))
_rl = pd.read_csv(TAB.parent / "data" / "processed" / "clubs.csv")
claim("Each club has one league for all seasons", _rl.club_id.is_unique and "season" not in _rl.columns)
claim("Clubs reached keep about the same share of partners at both dates, more than other clubs",
      abs(_pq.loc[("Neymar", "kept"), "mean_exposed"] - _pq.loc[("Saudi", "kept"), "mean_exposed"]) < 0.01
      and all(_pq.loc[(e, "kept"), "mean_exposed"] > _pq.loc[(e, "kept"), "mean_other"] for e in ("Neymar", "Saudi")))
claim("Clubs that sold to Saudi clubs did not gain more partners than similar clubs",
      _pq.loc[("Saudi", "partners"), "ci_low"] < 0 < _pq.loc[("Saudi", "partners"), "ci_high"])
_pt = t("neymar_pretrend").iloc[0]
_nd = t("neymar_did").set_index(["Unnamed: 0", "outcome"]).loc[("near_post", "log fee")]
claim("Neymar: near premiums rose before the transfer, not significantly; no rise without early 2017/18 moves or in log fees",
      _pt.near_rise_per_season > 0 and min(_pt.near_pre_p, _pt.near_rise_p) > 0.05 and _pt.near_late_lo < 0 < _pt.near_late_hi
      and _nd.ci_low < 0 < _nd.ci_high)
_ns = t("neymar_summary", index_col=0).iloc[:, 0]
claim("About half of the clubs that Neymar's fee reached received under EUR 1m each",
      0.45 < _ns["cascade_clubs_under_1m"] / _ns["cascade_clubs"] < 0.55)
claim("China in 2016/17: a near-pure sink, and its fees fell by about half the season after",
      _cn.sink_index["16/17"] > 0.95 and 0.4 < _cn.fees_in_m["17/18"] / _cn.fees_in_m["16/17"] < 0.6)
claim("Neymar: attack robustness steps (raw and z) not among the two largest",
      ast_.loc[("R_attack", "baseline", "Neymar"), "rank"] > 2 and ast_.loc[("z_R", "baseline", "Neymar"), "rank"] > 2)
claim("Largest attack-robustness z step at the 2022/23 date, with and without Saudi clubs",
      all(ast_.loc[("z_R", v, "date_2022"), "rank"] == 1 for v in ("baseline", "baseline_nosa")))
claim("No Saudi club among the top 5% of clubs by degree in any season; 2023/24 best Saudi rank just outside",
      (ab_.saudi_in_top == 0).all() and ab_.loc[2023, "saudi_best_rank"] > ab_.loc[2023, "top_k"])

# --- review revisions -----------------------------------------------------------------------------------
fv2_ = t("fifa_validation").dropna(subset=["dataset_intl_eur_bn_yoy", "FIFA_usd_bn_yoy"])
claim("Year-on-year changes of international fees agree with FIFA's (r > 0.9)",
      np.corrcoef(fv2_.dataset_intl_eur_bn_yoy, fv2_.FIFA_usd_bn_yoy)[0, 1] > 0.9)
claim("Time-respecting reachability and efficiency (z) fail the test at both events, both directions",
      not any(tst_.loc[(d, "all", m, ev), "significant"] for d in ("money", "player")
              for m in ("z_reach", "z_efficiency") for ev in ("Neymar", "Ronaldo")))
claim("Robustness to hub removal (z) fails the test at both events",
      not any(ast_.loc[("z_R", "baseline", ev), "significant"] for ev in ("Neymar", "Ronaldo")))
pl_ = t("significance_all_dates")
claim("Placebo table covers the Table 3 metrics at all nine dates and reproduces the event-date verdicts",
      set(pl_.metric) == set(sg_.metric) and len(pl_) == 9 * len(set(pl_.metric))
      and all(pl_.set_index(["metric", "date"]).loc[(r.metric, {"Neymar": 2017, "Ronaldo": 2023}[r.event]), "passes"]
              == bool(r.significant) for r in sg_.itertuples()))
_pp = set(map(tuple, sw_[(sw_.k == 2) & sw_.passes][["metric", "date"]].itertuples(index=False)))
_ps = lambda d: {m: _sw.loc[(2, m, d), "pct_change"] < 0 for m, x in _pp if x == d}
claim("App. E: none robust in 2018/19; lower premiums, Big-5 receipts and two-way trading in 2021/22; a lower top-20 share in 2024/25",
      _ps(2018) == {} and _ps(2021) == dict.fromkeys(["median_log_premium", "big5_seller_share", "reciprocity_x"], True)
      and _ps(2024) == {"top20_buyer_share": True})
claim("App. E: Messi's, Ronaldo's (2021) and Mbappé's (2024) moves cost EUR 17m between them",
      bc_[((bc_.season == 2021) | (bc_.season == 2024)) & bc_.player.str.contains("Messi|Ronaldo|Mbapp")].fee_m.sum() == 17)
# --- calibrated permutation test (notebook 14) ------------------------------------------------------
cs_ = t("calibrated_steps"); cj_ = t("calibrated_joint").set_index("date"); sc_ = t("significance_calibrated")
claim("Calibrated test covers 13 metrics x 2 events = 26 tests", len(cs_) == 26 and set(cs_.event) == {"Neymar", "Ronaldo"})
claim("Reported p is the larger of the two nulls", np.allclose(cs_.p, np.maximum(cs_.p_changes, cs_.p_levels)))
claim("No event step survives Benjamini-Hochberg correction at 10% (abstract: no single change significant)", (cs_.q >= 0.10).all())
claim("The two robust changes both have calibrated p > 0.05 (none significant even before correction)",
      sc_[sc_.significant].p.gt(0.05).all() and sc_.significant.sum() == 2)
claim("Neither event date moves money or topology jointly (joint p > 0.3 at both events)",
      (cj_.loc[[2017, 2023], ["money", "topology"]] > 0.3).all().all())
claim("No date moves topology or money jointly at p < 0.05",
      not (cj_[["money", "topology"]] < 0.05).any().any())
claim("Section 4.3: the lowest joint topology p of the nine dates is at 2022/23 (the post-COVID date)",
      cj_.topology.idxmin() == 2022 and len(cj_) == 9)
claim("Holm's correction, valid under any dependence between the tests, leaves nothing either: all 26 adjusted p-values are 1",
      (cs_.holm == 1).all() and (cs_.q <= cs_.holm).all())
from itertools import permutations as _perm  # noqa: E402
from math import comb as _comb  # noqa: E402
_dd = np.diff(t("shock_metric_panel", index_col=0).clustering_x)
_ord = np.array([abs(_dd[a] + 2 * _dd[b] + _dd[c]) for a, b, c in _perm(range(11), 3)])
claim("The exact p of the 'changes' null equals a direct count over every ordered choice of three of the eleven changes",
      abs((_ord >= abs(_dd[1] + 2 * _dd[2] + _dd[3]) - 1e-12).mean()
          - cs_.set_index(["event", "metric"]).p_changes[("Neymar", "clustering_x")]) < 1e-12
      and 11 * _comb(10, 2) == 495 and _comb(12, 2) * _comb(10, 2) == 2970)
claim("Unit tests show a single-season jump cannot reach small p under the changes null (text: rarely below 0.05)",
      "test_single_season_jump_cannot_reach_small_p_under_changes_null" in (TAB.parent / "tests" / "test_core.py").read_text())
fc_ = t("fact_check")
claim("Table A1 caption lists the sources' publishers in row order",
      [s.split("/")[2].replace("www.", "").replace("global.", "") for s in fc_.source] ==
      ["euronews.com", "beinsports.com", "euronews.com", "si.com", "si.com", "espn.com", "thescore.com",
       "thenationalnews.com"])

# --- Section 4.5: owners and agents (notebook 13) --------------------------------------------------
_own = pd.read_csv(TAB.parent / "data" / "external" / "gulf_ownership.csv", parse_dates=["start"]).set_index("club")
claim("PSG under QSI since 2011; the four PIF clubs from June 2023",
      _own.loc["PSG", "start"].year == 2011 and
      all(_own.loc[c, "start"] == pd.Timestamp("2023-06-05") for c in ["Al-Hilal", "Al-Nassr", "Al-Ittihad", "Al-Ahli"]))
_osh = t("owner_fee_share").set_index("season")
claim("Gulf-owned buyers' fee share in 2023/24 is above every earlier season of the window",
      _osh.loc[2023, "gulf"] > _osh.loc[:2022, "gulf"].max(), _osh.gulf.round(3).to_dict())
_opr = t("owner_premium").set_index("group")
claim("State-owned European clubs (City, PSG, Newcastle) pay no more than their leagues: 95% CI spans 0, p > 0.05",
      _opr.loc["state_big3", "lo"] < 0 < _opr.loc["state_big3", "hi"] and _opr.loc["state_big3", "p"] > 0.05)
claim("Saudi state clubs pay significantly more than other Saudi buyers (CI above 0, p < 0.001)",
      _opr.loc["saudi_state", "lo"] > 0 and _opr.loc["saudi_state", "p"] < 0.001)
claim("Private Gulf owners pay significantly more than their leagues (CI above 0)", _opr.loc["private", "lo"] > 0)
claim("City Football Group's other clubs do not differ significantly (p > 0.05)", _opr.loc["cfg", "p"] > 0.05)
_ocl = t("owner_clubs").set_index("club")
_eu = _ocl.loc[["Man City", "PSG", "Newcastle United"]]
_sa = _ocl[_ocl.group == "saudi_state"]
claim("European state clubs: sink index above the median of the 20 biggest non-Gulf spenders, but at least one of "
      "those 20 as high ('within the range of the elite'); Saudi state clubs exceeded by at most one of 20 and all "
      "above every European state club ('beyond it')",
      (_eu.sink > _eu.elite_median_sink).all() and (_eu.elite_above >= 1).all() and _sa.elite_above.max() <= 1
      and _sa.sink.min() > _eu.sink.max(), {"eu": _eu.sink.round(2).tolist(), "above": _eu.elite_above.tolist()})
claim("Premium regression keeps the player controls of Eq. 2 (age, age^2, position)",
      "I(age**2) + C(position)" in (TAB.parent / "notebooks" / "13_owners_agents.py").read_text())
claim("After takeovers: Newcastle, Almeria, Troyes and Bahia rose in their league's spending rank; Al-Qadsiah and "
      "Neom SC both ranked first, in leagues of the same size",
      all(_ocl.loc[c, "rank_post"] < _ocl.loc[c, "rank_pre"] for c in ["Newcastle United", "UD Almería", "Troyes", "Bahia"])
      and (_ocl.loc[["Al-Qadsiah", "Neom SC"], "rank_post"] == 1).all()
      and _ocl.loc["Al-Qadsiah", "n_league"] == _ocl.loc["Neom SC", "n_league"])
_ags = pd.read_csv(TAB / "agents_summary.csv", index_col=0)["value"]
claim("Family represented more famous moves than Mendes, Mendes more than Raiola, and no other agency more than one",
      _ags.family > _ags.mendes > _ags.raiola > 1 and _ags.other_agencies_max == 1)
claim("Gulf-owned vs other buyers, family-or-Mendes: not significant (Fisher p > 0.05)", _ags.fisher_p > 0.05)
_agc = pd.read_csv(TAB.parent / "data" / "external" / "agents_at_transfer.csv")
_r = lambda pl, se: _agc[(_agc.player == pl) & (_agc.season == se)].iloc[0]
claim("Neymar 2017 to PSG: family with Pini Zahavi; both Mbappe moves (2018, 2024): family",
      _r("Neymar", 2017).family == "yes" and "Zahavi" in _r("Neymar", 2017).agent_at_transfer
      and _r("Kylian Mbappé", 2018).family == "yes" and _r("Kylian Mbappé", 2024).family == "yes")
claim("Every named agent has a source URL", _agc[_agc.agent_at_transfer.notna()].source.fillna("").str.startswith("http").all())

# --- marker pass: statements that combine two macros ------------------------------------------------
_mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (TAB.parent / "report" / "numbers.tex").read_text()))
claim("Players 'mostly' reach less far than chance: in more than half of the seasons",
      2 * int(_mac["TrPlayerZNeg"]) > int(_mac["TrSeasons"]))
claim("Table 4 joint topology p-values are the calibrated joint p at each event date",
      _mac["CalJointNeyTopo"] == f"{cj_.loc[2017, 'topology']:.2f}" and _mac["CalJointSauTopo"] == f"{cj_.loc[2023, 'topology']:.2f}")
claim("Pass counts are over all 13 metrics at nine dates with two-season windows",
      _mac["NMetrics"] == "13" and int(t("sensitivity_step_width").query("k == 2").passes.sum()) == int(_mac["SwPassesKtwo"])
      and _mac["RobAtNey"] == _mac["RobAtSau"] == _mac["RulePass"] == "one")
claim("Section 4.1 placebo p is one-sided (plac >= obs in notebook 02)",
      "np.sum(plac >= obs)" in (TAB.parent / "notebooks" / "02_neymar.py").read_text())
claim("Ordinal macros match their rank macros",
      all(_mac[k + "Ord"].startswith(_mac[k]) for k in ("TrMonSauZRank", "AtSauZRank", "AtNeyZRank", "OwNewRankPre", "OwNewRankPost")))
_fv = t("fifa_validation", index_col=0)
claim("In 2023 the dataset's total and FIFA's grew by nearly the same factor (within 0.01); FIFA 2023 = US$9.63bn",
      abs(_fv.loc[2023, "dataset_intl_eur_bn_yoy"] - _fv.loc[2023, "FIFA_usd_bn_yoy"]) < 0.01 and _fv.loc[2023, "FIFA_usd_bn"] == 9.63)
_sw = [float(_mac[k]) for k in ("PaidSwPathRatioMin", "PaidSwPathRatioMax", "MoveSwPathRatioMin", "MoveSwPathRatioMax")]
# --- plain-language article: every number must be a macro ----------------------------------------------
import re as _re
_file = TAB.parent / "publication" / "article.tex"
if _file.exists():                                      # not part of the submission copy
    _art = _file.read_text()
    _body = _art.split("\\begin{document}", 1)[1].split("\\section{Sources and further reading}", 1)[0]
    _body = _re.sub(r"(?<!\\)%.*", "", _body)
    _body = _re.sub(r"\\(url|includegraphics(\[[^\]]*\])?|fontsize\{[^}]*\}|vspace|label|ref)\{[^}]*\}", "", _body)
    _body = _re.sub(r"\\\\\[[^\]]*\]|\\dimexpr[^}]*", "", _body)
    _months = "January|February|March|April|May|June|July|August|September|October|November|December"
    _bad = []
    for m in _re.finditer(r"\d+(?:[.,]\d+)*", _body):
        tok, after, before = m.group(), _body[m.end():m.end() + 12], _body[max(0, m.start() - 6):m.start()]
        if _re.fullmatch(r"(19|20)\d\d", tok) or _re.match(r"/\d\d", after) or _re.search(r"\d{4}/$", before) \
                or _re.match(rf" ({_months})", after) or (tok == "5" and after.startswith("\\%")):
            continue
        _bad.append(tok)
    claim("Plain-language article: no hand-typed numbers (only macros, years, seasons, dates and the 5% rule)",
          not _bad, _bad)
claim("Neymar's fee macro equals the dataset fee confirmed by the press check",
      t("fact_check").set_index("item").filter(like="Neymar, Barcelona", axis=0).dataset_eur_m.iloc[0] == 222)

# --- report layout: section lengths within the brief's suggested ranges ---------------------------------
import subprocess as _sp, shutil as _sh
_pdf = TAB.parent / "report" / "main.pdf"
if _sh.which("pdftotext") and _pdf.exists():
    _bb = _sp.run(["pdftotext", "-bbox", str(_pdf), "-"], capture_output=True, text=True).stdout
    _heads = {}
    for _pi, _pg in enumerate(_re.split(r"<page ", _bb)[1:], 1):
        _H = float(_re.search(r'height="([\d.]+)"', _pg).group(1))
        _w = _re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>([^<]*)</word>', _pg)
        for _i, (_x, _y, _t) in enumerate(_w[:-1]):
            _nx = _w[_i + 1][2]
            _key = (_t, _nx) if float(_x) < 80 and _t in "12345" else None
            if _key in [("1", "Research"), ("2", "Literature"), ("3", "Methodology"), ("4", "Results"), ("5", "Discussion")] \
                    or (_t == "References" and float(_x) < 80):
                _heads.setdefault(_nx if _t != "References" else "References", _pi + float(_y) / _H)
    _order = ["Research", "Literature", "Methodology", "Results", "Discussion", "References"]
    _len = {a: _heads[b] - _heads[a] for a, b in zip(_order, _order[1:]) if a in _heads and b in _heads}
    _rng = {"Research": (2, 3), "Literature": (1, 3), "Methodology": (1, 3), "Results": (2, 5), "Discussion": (1, 3)}
    for _k, (_lo, _hi) in _rng.items():
        claim(f"Brief: {_k} section is {_lo}-{_hi} pages (measured heading to heading in main.pdf)",
              _k in _len and _lo <= _len[_k] <= _hi, round(_len.get(_k, -1), 2))
    _np = int(_re.search(r"Pages:\s+(\d+)", _sp.run(["pdfinfo", str(_pdf)], capture_output=True, text=True).stdout).group(1))
    claim("Report is under 25 pages including the cover", _np <= 24, _np)

# --- Discussion: what the comparisons isolate; likely objections ---------------------------------------
_bcn = bc_.set_index(["player", "season"])
_ney, _mes = _bcn.loc[("Neymar", 2017)], _bcn.loc[("Lionel Messi", 2021)]
claim("Comparisons: Messi's 2021 free move linked the same clubs as Neymar's (Barcelona -> PSG), with no fee",
      (_mes.seller, _mes.buyer) == (_ney.seller, _ney.buyer) == ("Barcelona", "PSG") and _mes.fee_m == 0)
claim("Comparisons: neither Neymar's nor Messi's move raised near premiums (point estimates not positive)", _ney.did_near <= 0 and _mes.did_near <= 0)
claim("Objections: the movement layer keeps moves without a fee (only the paid layer filters on paid)",
      'if layer == "paid":\n        d = d[d.paid]' in (TAB.parent / "src" / "networks.py").read_text())

_stp = st.set_index(["metric", "event"])
claim("For fans: the median premium step at Neymar's date is smaller than at most of the nine dates (rank > 5 of 9)",
      _stp.loc[("median_log_premium", "Neymar"), "rank_of_9"] > 5)

# --- round 14: objections answered in place ------------------------------------------------------------
_tt = t("saudi_tie_turnover").set_index("season")
claim("Neither total fees nor the median premium moves at Neymar's date (rank > 2 of 9)",
      _stp.loc[("log_fees", "Neymar"), "rank_of_9"] > 2 and _stp.loc[("median_log_premium", "Neymar"), "rank_of_9"] > 2)

_numbers = (TAB.parent / "report" / "numbers.tex").read_text()
_tex_num = lambda k: float(re.search(r"\\newcommand\{\\" + k + r"\}\{(.*)\}", _numbers)[1].replace("{,}", ""))
series_ = lambda n: pd.read_csv(TAB / f"{n}.csv", index_col=0).iloc[:, 0]
# --- partners and planted shocks (notebooks 15 and 16) ---------------------------------------------------
_pt = t("partners").set_index(["layer", "network", "date"]).sort_index()
_pb = _pt.loc[("paid", "baseline")]
claim("Partners: the share of repeated links at both events lies strictly inside the range of the nine dates, in both layers",
      all(_pt.loc[(l, "baseline", d), "repeated"] > _pt.loc[(l, "baseline")].repeated.min()
          and _pt.loc[(l, "baseline", d), "repeated"] < _pt.loc[(l, "baseline")].repeated.max()
          for l in ("paid", "movement") for d in (2017, 2023)))
claim("Partners: survival, dissolution and overlap follow from the counts, and survival at both events lies inside the range of the other dates",
      np.allclose(_pt.survival, _pt.links_both / _pt.links_before) and np.allclose(_pt.survival + _pt.dissolved, 1)
      and np.allclose(_pt.repeated, _pt.links_both / _pt.links_after)
      and np.allclose(_pt.jaccard, _pt.links_both / (_pt.links_before + _pt.links_after - _pt.links_both))
      and all(_pb.survival.min() < _pb.survival[d] < _pb.survival.max() for d in (2017, 2023))
      and all(_pb.jaccard.min() < _pb.jaccard[d] < _pb.jaccard.max() for d in (2017, 2023)))
_un = t("undirected_null_steps")
_same = _un.pivot(index=["layer", "metric", "date"], columns="null", values="passes")
claim("Undirected null: the same changes pass as with the directed one, at all nine dates and in both layers",
      (_same.directed == _same.undirected).all() and len(_same) == 90
      and set(map(tuple, _un[(_un.layer == "paid") & (_un.null == "undirected") & _un.passes][["metric", "date"]].to_numpy()))
      == {("clustering", 2017), ("transitivity", 2023), ("assortativity", 2022)})
_cd = t("clustering_by_degree").set_index(["date", "metric"])
claim("Clustering by degree: clubs with 2-4 partners carry over four fifths of the rise at Neymar's date; hubs over nine tenths of transitivity's at the Saudi date",
      _cd.loc[(2017, "clustering"), "low"] > 0.8 * _cd.loc[(2017, "clustering"), "total"] > 0
      and _cd.loc[(2023, "transitivity"), "high"] > 0.9 * _cd.loc[(2023, "transitivity"), "total"] > 0 > _cd.loc[(2017, "transitivity"), "high"])
_cm = t("community_persistence").set_index("date")
claim("Communities: the partition changes no more at the Saudi date than at other dates, but most of the Saudi clubs' company does",
      _cm.ari.idxmax() == 2023 and _cm.company[2023] < 0.15 and (_cm.ari < _cm.ari_seeds).all() and 0.8 < _cm.saudi_before[2023] < 0.9
      and _cm.saudi_after[2023] > 0.99)
_bc3 = t("assort_bounds_check")
claim("Assortativity bounds: new starting networks move no position by 0.001 or more",
      (_bc3.position_best - _bc3.position).abs().max() < 0.001 and (_bc3.position_rand_best - _bc3.position_rand).abs().max() < 0.001)
_mf = t("missing_fees").set_index(["scenario", "metric", "date"]).sort_index()
_ms = t("missing_fees_saudi").set_index(["scenario", "season"])
_st3 = t("shock_step_tests").set_index(["metric", "event"])["pct_change"]
claim("Undisclosed fees: with recorded fees the script gives the report's steps",
      all(abs(_mf.loc[("recorded", m, d), "pct"] - _st3[(m, e)]) < 1e-5 for m in ("log_fees", "median_log_premium", "gini_spending",
          "top20_buyer_share", "non_big5_buyer_share", "big5_seller_share") for e, d in (("Neymar", 2017), ("Ronaldo", 2023))))
claim("Undisclosed fees: filled in from comparable moves, the share spent outside the Big-5 passes in every draw and no other money measure passes in most draws at either event",
      _mf.loc[("same odds", "non_big5_buyer_share", 2023), "passes"] == 1
      and all(_mf.loc[("same odds", m, d), "passes"] < 0.5 for m in _mf.loc["same odds"].index.levels[0] for d in (2017, 2023)
              if (m, d) != ("non_big5_buyer_share", 2023)))
claim("Undisclosed fees: if all were sales, that rise fails at drawn fee ratios and passes in every draw at the median ratio",
      _mf.loc[("all paid", "non_big5_buyer_share", 2023), "pct"] < 0.05 and _mf.loc[("all paid", "non_big5_buyer_share", 2023), "passes"] == 0
      and 0.15 < _mf.loc[("all paid, median", "non_big5_buyer_share", 2023), "pct"] < 0.22 and _mf.loc[("all paid, median", "non_big5_buyer_share", 2023), "passes"] == 1)
_fsh = t("missing_fees_shares").set_index("players")
from networks import load_clean as _lcl
_fsd = _lcl()[0].query("2014 <= season <= 2025").fee
claim("Undisclosed fees: 16% of moves have a fee, 22% are recorded as free and 62% are unknown; in the main dataset 30% are blank",
      np.allclose([(_fsd > 0).mean(), (_fsd == 0).mean(), _fsd.isna().mean()], _fsh.loc["all", ["paid", "free", "unknown"]].astype(float), atol=1e-5)
      and round(100 * _fsh.unknown["all"]) == 62 and round(100 * _fsh.unknown["main dataset"]) == 30 and _fsh.free["added"] == 0)
claim("Links: survival at both events lies within the range of the nine dates; Neymar's date is near the top of it",
      (lambda x: x.survival.min() < x.survival[2023] < x.survival[2017] < x.survival.max())(t("partners").query("layer == 'paid' and network == 'baseline'").set_index("date")))
claim("Undisclosed fees: the Saudi league stays a top-three buyer and a sink in every version",
      (_ms.loc[[(s, 2023) for s in ("same odds", "all paid", "all paid, median")], "spending_rank_hi"] <= 3).all()
      and (_ms.loc[[(s, 2023) for s in ("same odds", "all paid", "all paid, median")], "sink_lo"] > 0.9).all())
_pc = t("positive_control_smallest").set_index(["event", "shock"])
_ph = t("positive_control_hub").set_index(["f", "season"])
_pl9 = t("positive_control_limit")
claim("Planted shocks: all four kinds are noticed at 5% of links or less at both dates; only closed triangles at Neymar's date need none",
      _pc.f_flagged.notna().all() and (_pc.f_flagged <= 0.05).all() and set(_pc.index[_pc.f_flagged == 0]) == {("Neymar", "clustering")}
      and (_pc.f_flagged <= _pc.largest_feasible_f).all())
claim("The Saudi league's betweenness stayed below what two sales per purchase would give in 2023/24 and 2025/26",
      _ph.loc[(0.0, 2023), "betweenness_rank"] > _ph.loc[(2.0, 2023), "betweenness_rank"] and _ph.loc[(0.0, 2025), "betweenness_rank"] > _ph.loc[(2.0, 2025), "betweenness_rank"])
claim("Planted hub: no size up to eight sales per purchase is flagged in 80% of draws, and below eight almost none is",
      (_ph.new_metric_flagged < 0.8).all() and (_ph.loc[[0.5, 1.0, 2.0, 4.0]].new_metric_flagged < 0.2).all() and _ph.index.get_level_values("f").max() == 8)
_lr = t("league_ranks"); _sb = _lr[_lr.league == "Saudi Pro League"].set_index("season").betweenness_rank
claim("Saudi betweenness ranks of 2024/25 and 2025/26 lie within the league's range of 2014/15-2022/23",
      all(_sb.loc[:2022].min() <= _sb[y] <= _sb.loc[:2022].max() for y in (2024, 2025)))
claim("Planted hub: two sales per purchase in 2023/24 would lift the Saudi league above its best earlier betweenness rank",
      _ph.loc[(2.0, 2023), "betweenness_rank"] < _sb.loc[:2022].min() - 3)
_sk = t("league_flows_sink_index"); _sk = _sk[_sk.league == "Saudi Pro League"].set_index("season").sink_fees
claim("5: Saudi Arabia was already a sink before the surge (index above 0.5 in 2020/21-2022/23)",
      (t("league_flows_sink_index").query("league == 'Saudi Pro League' and 2020 <= season <= 2022").iloc[:, 4].astype(float) > 0.5).all())
_mvs = t("movement_steps")
claim("Movement layer (free moves included): no topology metric passes the robustness rule at either event date",
      not _mvs[_mvs.date.isin([2017, 2023])].passes.any() and _mvs.metric.nunique() == 7)
claim("Appendix B: on the movement layer no measure passes at any date; at Neymar's none ranks above 4th on all clubs; at the Saudi "
      "date path length is the largest step on all clubs, but below 5% and outside the top two on the fixed panel",
      not _mvs.passes.any() and _mvs[_mvs.date == 2017].rank_baseline.min() == 4
      and (lambda r: r.rank_baseline == 1 and 0.04 < r["pct_change"] < 0.05 and r.rank_balanced == 3)(_mvs.query("date == 2023 and metric == 'avg_path_x'").iloc[0]))
_pc1 = t("partner_clubs").query("league == 'SA1'").set_index(["layer", "date"])
_pc2 = t("partner_clubs_saudi").set_index(["layer", "first_season"])
claim("Saudi clubs' partner clubs: the largest relative rise of the 32 leagues at the Saudi date, in both layers",
      all(_pc1.rank_ratio[(k, 2023)] == 1 and _pc1.after[(k, 2023)] > 1.5 * _pc1.before[(k, 2023)] for k in ("paid", "movement"))
      and t("partner_clubs").league.nunique() == 32)
claim("Saudi clubs' partner clubs: from a low base (most leagues still have more), and in the paid layer also the largest rise at Neymar's date",
      all(_pc1.rank_after[(k, 2023)] > 16 for k in ("paid", "movement")) and _pc1.rank_ratio[("paid", 2017)] == 1)
claim("Saudi clubs' partner clubs: the rise remains on the fixed panel and with the relegated clubs, and passes every earlier pair of seasons",
      all(_pc2.loc[(k, 2023), c] > 1.5 * _pc2.loc[(k, 2021), c] for k in ("paid", "movement") for c in ("partners", "partners_fixed_panel", "partners_with_relegated"))
      and all(_pc2.loc[k].partners.loc[:2021].max() < _pc2.loc[(k, 2023), "partners"] for k in ("paid", "movement")))
_cal = t("calibrated_steps").query("event == 'Ronaldo'").set_index("metric")
claim("5: at the Saudi date modularity has a smaller p than the share spent outside the Big-5; after correction both are equal and not significant",
      _cal.p["modularity_x"] < _cal.p["non_big5_buyer_share"] and round(_cal.q["modularity_x"], 2) == round(_cal.q["non_big5_buyer_share"], 2) > 0.9)
claim("5: Saudi Arabia ranked 11th-20th by spending in the four seasons before the surge and in the top five in each season since",
      (lambda r: r.loc[2019:2022].min() == 11 and r.loc[2019:2022].max() == 20 and r.loc[2023:].max() <= 5)(
          t("league_ranks").query("league == 'Saudi Pro League'").set_index("season").spending_rank))
_cmp = t("community_persistence").set_index("date")
claim("Appendix C: communities before and after the Saudi date agree more than at any other date, but less than two runs on one network",
      _cmp.ari.idxmax() == 2023 and _cmp.ari[2023] < _cmp.ari_seeds[2023])
_rc = t("rich_club_summary").set_index("window")
claim("Appendix C: the rich-club coefficient of the 50 and 100 best-connected clubs is above 1 in all four windows",
      (_rc.loc[["neymar_pre", "neymar_post", "ronaldo_pre", "ronaldo_post"], ["rho_top50", "rho_top100"]] > 1).all().all())
claim("3.2: the club comparison leaves the Saudi clubs out at the Saudi date only (notebook 18)",
      (lambda s: "club_changes(df, league, t, drop=SAUDI) for t in (2017, 2019, 2021, 2023)" in s
       and "changes = {t: club_changes(df, league, t) for t in" in s)((TAB.parent / "notebooks" / "18_exposed_clubs.py").read_text()))
_al = t("sensitivity_step_width").query("k == 2")
def _fee_step(net, y):
    f = t("metric_panels").query("network == @net").set_index("season").total_fees_bn
    return f.loc[y:y + 1].mean() - f.loc[y - 2:y - 1].mean()
claim("Total fees rose more at 2022/23 than at the Saudi date, and most of either rise remains without Saudi clubs",
      _fee_step("baseline", 2022) > _fee_step("baseline", 2023)
      and all(_fee_step("no_saudi", y) > 0.75 * _fee_step("baseline", y) for y in (2022, 2023)))
claim("Calibrated test: an unlimited shock to one topology metric never reaches q < 0.05 (floor 1/495, so q is at least 26/495)",
      len(_pl9) == 14 and (_pl9.q > 0.05).all() and (_pl9.p >= _pl9.p_floor - 1e-12).all() and 26 * _pl9.p_floor.max() > 0.05)
claim("Study period: the abstract's count is the sum of the season counts and is below the full cleaned file",
      _tex_num("StudyRows") == t("coverage_by_season")["all moves"].sum() < series_("cleaning_audit")["final_rows"])

_sp = t("shock_metric_panel", index_col=0).median_log_premium
claim("4.1: the median premium was as high in 2016/17 as in 2017/18 (both round to PremMedBoth), so it had not risen in Neymar's season",
      f"{100 * (np.exp(_sp[2016]) - 1):.0f}" == f"{100 * (np.exp(_sp[2017]) - 1):.0f}" == re.sub(r"\D", "", _mac["PremMedBoth"]) and _sp[2017] <= _sp[2016])
_hb = t("positive_control_hub").set_index(["f", "season"]).betweenness_rank
_bt = t("league_ranks").query("league == 'Saudi Pro League' and season < 2023").betweenness_rank.min()
claim("4.3: two sales per purchase lift the Saudi betweenness rank above every earlier rank in all three seasons",
      all(_hb[(2, y)] < _bt for y in (2023, 2024, 2025)))
claim("4.2: Figure A5 has 32 nodes other than the Saudi one", int(_mac["NetOtherNodes"]) == t("league_network_summary").set_index("window").loc["after", "league_nodes"] - 1)
_sk = t("league_flows_sink_index").query("season >= 2020").pivot(index="season", columns="league", values="sink_fees")
claim("Figure 3: the Saudi Pro League has the highest sink index of the four leagues in every season since 2020/21 except 2022/23",
      [y for y, d in t("league_flows_sink_index").query("season >= 2020").groupby("season") if d.loc[d.sink_fees.idxmax(), "league"] != "Saudi Pro League"] == [2022])

_fu = t("fee_step_units")
_mv = t("partners").query("layer == 'movement' and date == 2023").set_index("network").rank_mixing
claim("Section 1: the assortativity range and the small-world ratios cover the same six seasons",
      set(t("assort_range").season) == set(t("small_world").season) and t("assort_range").season.nunique() == 6)

# --- clubs that the money reached (notebook 18) ---
_xc = t("exposed_clubs").set_index(["event", "date", "outcome"])
_xm = pd.concat([_xc.loc[[("Neymar", 2017, o) for o in ("kept", "clustering", "two_way", "partners")]],
                 _xc.loc[[("Saudi", 2023, o) for o in ("kept", "clustering", "two_way", "partners")]]])
claim("Table exposed: one clear difference, Neymar's number of partners, typical of other large sales",
      [i for i, r in _xm.iterrows() if r.ci_low > 0 or r.ci_high < 0] == [("Neymar", 2017, "partners")]
      and 0.025 < _xc.loc[("Neymar", 2017, "partners"), "placebo_share_below"] < 0.975)
claim("Reached clubs returned to earlier partners about as often: both intervals include 0, over a thousand clubs each",
      all(_xc.loc[k, "ci_low"] < 0 < _xc.loc[k, "ci_high"] for k in [("Saudi", 2023, "kept"), ("Neymar", 2017, "kept")])
      and (_xm.n_clubs > 1000).all())
_xl = t("exposed_lead_change").iloc[0]
claim("Sellers to Saudi clubs: no change at the surge from the earlier dates", _xl.ci_low < 0 < _xl.ci_high, _xl.round(4).to_dict())
claim("Sellers to Saudi clubs: not unusual among fee-matched groups", 0.025 < _xc.loc[("Saudi", 2023, "kept"), "placebo_share_below"] < 0.975)
claim("Neymar's kept-partner difference is not unusual among other large sales (inside the middle 95%)", 0.025 < _xc.loc[("Neymar", 2017, "kept"), "placebo_share_below"] < 0.975)
from panel import load_panels, step_rank
_nsp = load_panels()["no_saudi"]
_nb = {d: step_rank(_nsp.non_big5_buyer_share, d)[0] for d in range(2016, 2025)}
claim("4.3: without Saudi clubs the shift outside the Big-5 is larger than at every earlier date, and within 0.2 points of the one at 2024/25",
      _nb[2023] > max(_nb[d] for d in range(2016, 2023)) and abs(_nb[2024] - _nb[2023]) < 0.002)
# rebuilt from the cleaned transfers, not from the project's own tables
_tc = pd.read_csv(TAB.parent / "data" / "processed" / "transfers_clean.csv.gz", low_memory=False)
_lc = pd.read_csv(TAB.parent / "data" / "processed" / "clubs.csv").set_index("club_id").league
_tp = _tc[_tc.paid & _tc.season.between(2014, 2025)]
_seller, _buyer = _tp.src.map(_lc).fillna("none"), _tp.dst.map(_lc).fillna("none")
_share = lambda who: _tp[who].groupby(_tp.season).fee.sum() / _tp.groupby("season").fee.sum()
_move = lambda y: 100 * (y.loc[[2023, 2024]].mean() - y.loc[[2021, 2022]].mean())
_big5 = ["GB1", "ES1", "L1", "IT1", "FR1"]
_all_rise, _sa_rise = _move(_share(~_buyer.isin(_big5))), _move(_share(_buyer.eq("SA1")))
claim("Abstract, 4.3, 5: Saudi clubs paid about three quarters of the rise in the share spent outside the Big-5 (6.6 of 8.9 points)",
      0.7 < _sa_rise / _all_rise < 0.78 and _mac["NbRiseSa"] == f"{_sa_rise:.1f}" and _mac["NbRise"] == f"{_all_rise:.1f}", (_sa_rise, _all_rise))
_rank23 = lambda q: _tp[q & _tp.season.eq(2023) & _buyer.ne("none")].groupby(_buyer).fee.sum().rank(ascending=False)["SA1"]
claim("4.2: Saudi Arabia is second in 2023/24 by fees paid to other leagues and fourth if fees within a league are counted",
      _rank23(_seller.ne(_buyer)) == 2 and _rank23(_seller.eq(_seller)) == 4)
_raw_main = TAB.parent / "data" / "raw" / "transfers.csv.gz"
if _raw_main.exists():
    _add = _tc[~_tc.player_id.isin(set(pd.read_csv(_raw_main, usecols=["player_id"]).player_id))]
    _late = {y: (_add.season.eq(y) & (_add.date >= f"{y}-11-01")).sum() for y in range(2022, 2026)}
    claim("3.1: the second source was compiled in October 2025, so it adds almost no move from November 2025 on (over 2,000 in each season before)",
          _late[2025] < 100 and min(_late[y] for y in (2022, 2023, 2024)) > 2000, _late)
_ps = t("positive_control_smallest").set_index(["event", "shock"]).links_flagged
claim("4.3: reordering twelve seasons gives a step 495 equally likely values, the inverse of the smallest p",
      round(1 / _pl9.p_floor.iloc[0]) == 11 * 10 * 9 // 2 == 495)
claim("4.1: the cascade versions change only the time window (length or lead) and the minimum amount, and include the baseline",
      all(i.startswith("baseline") or "window" in i or "lead" in i or "packet" in i for i in t("cascade_sensitivity", index_col=0).index))
claim("4.2: Premier League clubs' share of income from Saudi clubs is above the 6.5% of all other clubs",
      t("saudi_dependency_by_league", index_col=0).loc["GB1", "saudi_share"] > 0.07)
_rs = t("saudi_resale_model").query("basis == 'purchases'").set_index("model")
claim("4.2: the two simpler resale models are the plain market rate and age alone, both expecting over twice the resales seen",
      set(_rs.index) == {"market average", "age", "full"} and (_rs.expected > 2 * _rs.observed).all())

# --- players the main dataset leaves out, and other versions of the data (src/history.py) ---------------------
_gp = t("history_gap").astype({"season": str}).set_index(["version", "season"])
_hs = t("history_steps").set_index(["run", "event", "metric"]).sort_index(); _hh = t("history_headlines").set_index("run")
claim("3.1: early seasons miss more players than late ones, before and after adding players; after it no season misses over 3.2%",
      all(_gp.loc[v].share[[str(y) for y in range(2014, 2024)]].is_monotonic_decreasing for v in ("before", "main"))
      and _gp.loc["main"].share[[str(y) for y in range(2014, 2026)]].max() < 0.032)
claim("3.1: all but one of the players last seen before 2023/24 have no transfers in the main dataset",
      _gp.loc[("before", "old"), "players"] - _gp.loc[("before", "old"), "missing"] == 1)
_rw = TAB.parent / "data" / "raw"
if (_rw / "transfer_history.csv").exists():
    _pn, _mv = pd.read_csv(_rw / "players.csv.gz"), set(pd.read_csv(_rw / "transfers.csv.gz", usecols=["player_id"]).player_id)
    _ms = ~_pn.player_id.isin(_mv)
    claim("3.1: Hazard and Higuain are among the players without transfers in the main dataset",
          all(_ms[_pn.name == n].sum() == 1 for n in ("Eden Hazard", "Gonzalo Higuaín")))
    claim("Limitations: players still without transfers are mostly of low value (over 90% never worth EUR 1m or unknown)",
          (~(_pn[_ms & ~_pn.player_id.isin(set(pd.read_csv(_rw / "transfer_history.csv", usecols=["player_id"]).player_id))]
             .highest_market_value_in_eur >= 1e6)).mean() > 0.9)
_vv = ["before", "main", "everyone", "main_long", "long"]
claim("4.5: the share spent outside the Big-5 passes in four of five versions; in the fifth it is the largest step on all clubs but not on the balanced panel",
      [v for v in _vv if not _hs.loc[(v, "Saudi", "non_big5_buyer_share"), "robust"]] == ["main_long"]
      and _hs.loc[("main_long", "Saudi", "non_big5_buyer_share"), "rank_baseline"] == 1
      and _hs.loc[("main_long", "Saudi", "non_big5_buyer_share"), "rank_tracked"] <= 3)
claim("4.5: two-way trading doubled and passed on the main dataset alone, and passes in no other version",
      _hs.loc[("before", "Neymar", "reciprocity_x"), "pct"] > 1 and [v for v in _vv if _hs.loc[(v, "Neymar", "reciprocity_x"), "robust"]] == ["before"])
claim("4.5: clustering fails on the main dataset alone and passes on the data of the report",
      not _hs.loc[("before", "Neymar", "clustering_x"), "robust"] and _hs.loc[("main", "Neymar", "clustering_x"), "robust"],
      {v: bool(_hs.loc[(v, "Neymar", "clustering_x"), "robust"]) for v in _vv})
claim("4.5: the Saudi rank and sink index barely move, and sellers to Saudi clubs never keep significantly fewer partners",
      (_hh.saudi_rank == 2).all() and _hh.saudi_sink.min() > 0.96 and (_hh.kept_high > 0).all())
_hl = t("history_leagues").set_index(["league", "season"]).sort_index()
claim("4.2: Russia was second by spending in 2012/13, a high spender for four seasons, and faded; the Saudi peak share is close to Russia's",
      _hl.loc[("RU1", 2012), "rank"] == 2 and _hl.loc["RU1"].share.idxmax() == 2012 and _hl.loc["RU1"].share.loc[2010:2013].min() > 0.065
      and _hl.loc["RU1"].share.loc[2014:].max() < 0.04 and abs(_hl.loc["RU1"].share.max() - _hl.loc["SA1"].share.max()) < 0.01)
_fs = t("neymar_first_step")
claim("Figure 2: Barcelona's purchases exceed the fee, and the fee covers the same part of each",
      _fs.fee_m.sum() > 222 and (_fs.amount_m / _fs.fee_m - 222 / _fs.fee_m.sum()).abs().max() < 1e-3)
_ag = t("saudi_ages", index_col=0).median_age_in
claim("5: the median age of Saudi arrivals fell in each season after 2023/24", _ag["23/24"] > _ag["24/25"] > _ag["25/26"])

_cs = t("calibrated_steps").set_index(["event", "metric"])
claim("4.3: modularity at the Saudi date has the smallest p of all 26 tests, and the largest step of the nine dates",
      _cs.p.idxmin() == ("Ronaldo", "modularity_x") and _srk(_lp()["baseline"].modularity_x, 2023)[1] == 1)
claim("4.3: modularity at the Saudi date is outside the top two on both fixed panels",
      _srk(_lp()["balanced"].modularity_x, 2023)[1] > 2 and _srk(_lp()["balanced_saudi"].modularity_x, 2023)[1] > 2)
_ps = t("positive_control_smallest").set_index(["event", "shock"]).f_flagged
claim("4.3: every planted shock is noticed, and only closed triangles at Neymar's date pass without one",
      _ps.notna().all() and list(_ps[_ps == 0].index) == [("Neymar", "clustering")])
_fm = pd.read_csv(TAB.parent / "data" / "processed" / "transfers_clean.csv.gz", usecols=["date", "fee"])
claim("5: February to May carry under 5% of all fees (main windows closed)",
      _fm[_fm.date.str[5:7].isin(["02", "03", "04", "05"])].fee.sum() / _fm.fee.sum() < 0.05)
_at = t("blockbuster_attention")
claim("Appendix E: the candidates without page views are all from summer 2015",
      (_at[_at.peak_excess.isna()].season == 2015).all() and _at.peak_excess.isna().sum() == 3)

_bk = t("break_by_league").set_index("dropped")
claim("4.3: without Big-5 clubs under a third of the 2022/23 rise in mixing by size is left; without any one league at least three quarters",
      _bk.share_kept["Big-5"] < 1 / 3 and _bk.share_kept.drop(["Big-5", "none"]).min() >= 0.75)
_td = t("step_top_date_attribution").set_index("metric").loc["assortativity_x"]
claim("4.3: without the Saudi clubs the 2022/23 rise in mixing by size keeps at least 85% of its size",
      _td["Saudi clubs removed"] / _td["all clubs"] >= 0.85)
_pc = _lp()
_top2 = [(t_, m) for t_ in (2017, 2023) for m in ("log_fees", "median_log_premium", "gini_spending", "top20_buyer_share",
         "non_big5_buyer_share", "big5_seller_share", "reciprocity_x", "clustering_x", "assortativity_x", "rich_club20_x", "modularity_x",
         "avg_path_x", "giant_frac_x") if _srk(_pc["baseline"][m], t_)[1] <= 2]
_fall = [(t_, m) for t_, m in _top2 if _srk(_pc["balanced"][m], t_)[1] > 2]
claim("4.3: of the seven changes in the top two on all clubs, five fall out of it on the fixed panel, and the other two are the robust ones",
      len(_top2) == 7 and len(_fall) == 5 and set(_top2) - set(_fall) == {(2017, "clustering_x"), (2023, "non_big5_buyer_share")},
      f"{_top2} {_fall}")

_hc = t("history_steps"); _hc = _hc[(_hc.event == "Neymar") & (_hc.metric == "clustering_x")].set_index("run")
claim("4.5: clustering at Neymar's date passes in three of the five versions of the data, most strongly with every player",
      len(_hc) == 5 and _hc.robust.sum() == 3 and _hc[_hc.robust].pct.idxmax() == "everyone"
      and (_hc.loc["everyone", ["rank_baseline", "rank_tracked", "rank_balanced"]] == 1).all())

claim("4.2: before 2023/24 the Saudi league's best spending rank was in 2018/19, and no other earlier season reached the top ten",
      _lbs.spending_rank.loc[:2022].idxmin() == 2018 and (_lbs.spending_rank.loc[:2022].drop(2018) > 10).all())

_ul, _us2 = t("unfinished_loans"), t("unfinished_loans_steps")
_b2 = t("betweenness_leagues_only").set_index(["version", "season"])
claim("Unfinished loans: hidden loans are under 6% of 2025/26 moves, and no season has 50 loans with a fee",
      0 < _ul[_ul.season == 2025].hidden.sum() / _ul[_ul.season == 2025].moves_kept.iloc[0] < 0.06 and _ul.groupby("season").with_fee.sum().max() < 50)
claim("Unfinished loans: with every season treated alike the same two changes are robust on the paid layer, and none on the movement layer",
      all(set(map(tuple, g[g.robust][["date", "metric"]].to_numpy())) == ({(2017, "clustering_x"), (2023, "non_big5_buyer_share")} if k[1] == "paid" else set())
          for k, g in _us2.groupby(["version", "layer"])))
claim("Unfinished loans: the Saudi sink index (to 0.001) and main betweenness ranks do not move",
      all(abs(_b2.loc[(v, y), "sink_index"] - _b2.loc[("baseline", y), "sink_index"]) < 0.001
          and _b2.loc[(v, y), "betweenness_rank"] == _b2.loc[("baseline", y), "betweenness_rank"] for v in ("kept", "equal") for y in (2023, 2024, 2025)))
claim("Leagues-only betweenness: same ranks as notebook 03, and in every version and season at least 8 places below the spending rank",
      all(_b2.loc[("baseline", y), "leagues_only_rank"] == _lbs.betweenness_rank_leagues_only[y] for y in (2023, 2024, 2025))
      and all(_b2.loc[(v, y), "leagues_only_rank"] - _lbs.spending_rank[y] >= 8 for v in ("baseline", "kept", "equal") for y in (2023, 2024, 2025))
      and all(_b2.loc[("baseline", y), "leagues_only_lo"] > _lbs.spending_rank[y] + 8 for y in (2023, 2024, 2025)))
_rc = t("resale_checks").iloc[0]
claim("Resale model: every Saudi purchase has its full two years, 4 lies below the 95% prediction interval, and p stays under 0.02 with refits and with complete follow-up",
      _rc.saudi_purchases == _rc.saudi_in_model == 50 and _rc.saudi_short == 0 and _rc.predict_lo == 5 and max(_rc.p_exact, _rc.p_with_refits, _rc.p_full_followup) < 0.02)
claim("Resale model: calibrated within 2 points in every tenth of the market; the departures shortfall holds without 2025/26",
      _rc.calibration_max_gap < 0.02 and _rc.dep_no_last_obs < 0.5 * _rc.dep_no_last_exp and _rc.dep_no_last_p < 0.001)
claim("Power: the smallest possible p (1/495) is above 0.05/26, which a lone change would need under Benjamini-Hochberg", 1 / 495 > 0.05 / 26)

# --- wording corrected in v3.19 ------------------------------------------------------------------------
_ts = t("temporal_reach_seasons"); _ts = _ts[(_ts.direction == "money") & (_ts.variant == "all")].copy()
_ts["excess"] = _ts.t_reach - _ts.null_reach


def _reach(metric, net):
    """Step of a reachability measure at the nine dates (Eq. 4)."""
    y = _ts[_ts.net == net].set_index("season")[metric]
    return pd.Series({d: (y[d] + y[d + 1] - y[d - 1] - y[d - 2]) / 2 for d in range(2016, 2025)})


_rank = lambda metric, date: max(_reach(metric, n).abs().rank(ascending=False)[date] for n in ("baseline", "tracked", "balanced"))
claim("App. C: at the Saudi date money's raw reach passes the screen, but not its excess over shuffled dates or its z-score; at Neymar's none does",
      _rank("t_reach", 2023) <= 2 and tst_.loc[("money", "all", "t_reach", "Ronaldo"), "pct_change_reach"] >= 0.05
      and _rank("excess", 2023) > 2 and _rank("z_reach", 2023) > 2
      and all(_rank(m, 2017) > 2 for m in ("t_reach", "excess", "z_reach")))
claim("App. C: shuffled dates give most of the rise in money's reach at the Saudi date, on every main set of clubs",
      all(_reach("null_reach", n)[2023] > 0.5 * _reach("t_reach", n)[2023] for n in ("baseline", "tracked", "balanced")))
_fd = t("did_fake_dates"); _fd = _fd[~_fd.real_event]
claim("4.1: near premiums fell significantly at two of the four other dates, 2019/20 and 2021/22",
      len(_fd) == 4 and set(_fd[_fd.p < 0.05].event_season) == {"19/20", "21/22"} and (_fd[_fd.p < 0.05].near_post < 0).all())
_raw = TAB.parent / "data" / "raw" / "transfers.csv.gz"
claim("3.1: the main dataset has 175,165 transfers, before the second source is added",
      not _raw.exists() or len(pd.read_csv(_raw, usecols=["player_id"])) == 175165)
claim("Table A1: the dataset leaves the fee of Ronaldo's move to Al-Nassr blank",
      t("fact_check").set_index("item").filter(like="Al-Nassr (Jan 2023)", axis=0).dataset_eur_m.isna().all())

# --- wording corrected in v3.20 ------------------------------------------------------------------------
_st = t("shock_step_tests"); _sm = _st[_st.kind == "money"].set_index(["event", "metric"])
claim("5: at Neymar's date the only money step in the top two on all clubs is the Gini, which is under 5%, so no money measure passes",
      set(_sm.loc["Neymar"][_sm.loc["Neymar"].rank_of_9 <= 2].index) == {"gini_spending"} and abs(_sm.loc[("Neymar", "gini_spending"), "pct_change"]) < 0.05)
claim("Table 6: Big-5 clubs' share of the money traced equals their share of all fees (to a point)",
      re.search(r"\\NeyBigShare\}\{(.*?)\}", _numbers)[1] == re.search(r"\\AllBigShare\}\{(.*?)\}", _numbers)[1])
claim("4.3: without Saudi clubs the rise at the Saudi date is second only to 2024/25",
      _tex_num("NbNoSaNext") > _tex_num("AttNbNoSa") > _tex_num("NbNoSaAny"))
claim("Abstract: from 2023/24 the Saudi betweenness ranks span 17th to 30th, all in the bottom half of 32",
      sorted(_lbs.betweenness_rank[[2023, 2024, 2025]]) == [17, 29, 30])
if _raw.exists():
    _r = pd.read_csv(_raw, usecols=["player_name", "transfer_date", "to_club_name", "transfer_fee"])
    _r = _r[(_r.player_name == "Kylian Mbappé") & (_r.transfer_fee == 180e6)]
    claim("5: the dataset dates Mbappé's 180m move to July 2018", len(_r) == 1 and _r.transfer_date.iloc[0].startswith("2018-07"), str(_r.values))
if (TAB.parent / "data" / "processed" / "transfers_clean.csv.gz").exists():
    from cascade import benchmark_sales, trace
    from networks import load_clean
    _d = load_clean()
    _d = _d[0] if isinstance(_d, tuple) else _d
    _pd = _d[_d.paid]; _sl = benchmark_sales(_pd, _d.date.max())
    _ni = _sl.index[_sl.player_name.str.contains("Neymar") & (_sl.season == 2017)][0]; _n = _sl.loc[_ni]
    _f = trace(_pd, int(_n.src), int(_n.dst), _n.fee, _n.date, seed_index=_ni); _f = _f[_f.hop > 0]
    _all, _in = set(_f.receiver), set(_f[_d.season.loc[_f.idx].to_numpy() <= 2018].receiver)
    claim("Table 4: most of the 231 clubs missing from the 141 were reached after the two seasons compared",
          len(_all) == 231 and len(_all - _in) > 0.5 * (231 - 141), f"{len(_all)} {len(_in)}")

# --- v3.22: the simpler version -------------------------------------------------------------------------
_pr = t("saudi_prices").set_index(["period", "purchases_by"])
_now, _bef = _pr.loc["2023/24-2025/26"], _pr.loc["2021/22-2022/23"]
_same = "Saudi clubs against others, similar players"
claim("4.2: Saudi clubs paid more than other buyers for similar players of other leagues (interval above 1)",
      1 < _now.loc[_same, "lo"] < _now.loc[_same, "median_ratio"], _now.loc[_same].to_dict())
claim("App C: the medians alone do not settle it (the Saudi interval covers the other buyers' median)",
      _now.loc["Saudi clubs, from other leagues", "lo"] < _now.loc["Other clubs, from other leagues", "median_ratio"]
      < _now.loc["Saudi clubs, from other leagues", "hi"])
claim("App C: before the surge the same model already gives a rise, though its interval includes none",
      _bef.loc[_same, "lo"] < 1 < _bef.loc[_same, "median_ratio"])
_ra = t("rule_rate").set_index("null").drop("observed")
claim("3.2: most random orders have a robust change at a date, and more so at one of our two events or both",
      (_ra.any_at_an_event.astype(float) > 0.5).all() and (_ra.any_at_a_date.astype(float) > 0.5).all())
_ex = t("exposed_clubs")
_tw = _ex[(_ex.outcome == "two_way") & (((_ex.event == "Saudi") & (_ex.date == 2023)) | ((_ex.event == "Neymar") & (_ex.date == 2017)))]
claim("App C: two-way trading of the clubs reached shows no clear difference at either event",
      len(_tw) == 2 and (_tw.ci_low < 0).all() and (_tw.ci_high > 0).all(), str(_tw.values.tolist()))
claim("3.1: most players without transfers were last seen before 2023/24",
      _tex_num("GapOld") - 1 > 0.5 * _tex_num("GapAll"))
claim("4.1: near premiums fell significantly at two of the four other dates", _tex_num("FakeNSig") == 2 and _tex_num("FakeN") == 4)
claim("4.2: by leagues-only betweenness Saudi Arabia is far below its spending rank in every season from 2023/24",
      all(int(re.search(r"\\%s\}\{(\d+)" % b, _numbers)[1]) >= 4 * int(re.search(r"\\%s\}\{(\d+)" % a, _numbers)[1])
          for a, b in (("SauSpendRankTwoThree", "SaOnlyA"), ("SauSpendRankTwoFour", "SaOnlyB"), ("SauSpendRankTwoFive", "SaOnlyC"))))
claim("4.2: Saudi Arabia has stayed in the top five by spending",
      all(int(re.search(r"\\%s\}\{(\d+)" % a, _numbers)[1]) <= 5 for a in ("SauSpendRankTwoThree", "SauSpendRankTwoFour", "SauSpendRankTwoFive")))
claim("4.2: without Saudi clubs money still links at least 99% of the pairs of other clubs that it linked before",
      float(re.search(r"\\TiSauMonRange\}\{.*?--([\d.]+)", _numbers)[1]) <= 1.0)

claim("App C: clubs with 2-4 partners supply most of the rise in local clustering, hubs most of that in transitivity",
      _tex_num("CdLow") > 0.5 * _tex_num("CdTotal") and _tex_num("CdHubSau") > 0.5 * _tex_num("CdTransSau"))
claim("4.2: removing the Saudi clubs changes the giant component about as much as removing similar clubs (|z| < 1)",
      abs(_tex_num("RemZGiant")) < 1)

# --- report --------------------------------------------------------------------------------------------
w = max(len(r[1]) for r in results)
for ok, text, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {text}" + ("" if ok or not detail else f"   <- {detail}"))
n_fail = sum(not r[0] for r in results)
print(f"\n{len(results) - n_fail}/{len(results)} claims hold")
sys.exit(1 if n_fail else 0)
