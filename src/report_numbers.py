"""Generate report/numbers.tex (one LaTeX macro per number quoted in the report) and the
report's data tables, directly from the CSV outputs in tables/.

No number in the report is typed by hand: every figure quoted in report/main.tex is a macro
defined here from an analysis output, so it can be traced back to the notebook that made it.

Usage:  python src/report_numbers.py     (after ./run_notebooks.sh)
"""
from __future__ import annotations

import pathlib

import re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
OUT = ROOT / "report"


def t(name, **kw):
    return pd.read_csv(TAB / f"{name}.csv", **kw)


def series(name):
    s = pd.read_csv(TAB / f"{name}.csv", index_col=0).iloc[:, 0]
    return s


def lab(y: int) -> str:
    return f"{y % 100:02d}/{(y + 1) % 100:02d}"


def f0(x): return f"{float(x):,.0f}".replace(",", "{,}")
def f1(x): return f"{float(x):.1f}"
def f2(x): return f"{float(x):.2f}"
def f3(x): return f"{float(x):.3f}"
def pct(x, d=0): return f"{100 * float(x):.{d}f}\\%"
def sgn(x, d=2): return f"{float(x):+.{d}f}".replace("-", "\\textminus{}")


def pctile(x):
    """0.75 -> '75th' (for 'the 75th percentile')."""
    return ordinal(100 * float(x))


def ordinal(x):
    n = int(round(float(x)))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


M: dict[str, str] = {}

# --- data and cleaning -------------------------------------------------------------------
a = series("cleaning_audit")
M.update(RawRows=f0(a["raw_rows"]), FinalRows=f0(a["final_rows"]), BridgedRows=f0(a["bridged_rows"]),
         LoanRows=f0(a["loan_rows"]), YouthMapped=f0(a["youth_clubs_mapped"]), YouthFound=f0(a["youth_clubs_found"]))
cov = t("coverage_by_season", index_col=0)
M.update(FeesFirst=f2(cov["fees (EUR bn)"].iloc[0]), FeesLast=f2(cov["fees (EUR bn)"].iloc[-1]),
         PaidGrowth=f1(cov["paid moves"].iloc[-1] / cov["paid moves"].iloc[0]),
         TrackedGrowth=f1(cov["both clubs tracked"].iloc[-1] / cov["both clubs tracked"].iloc[0]),
         AllGrowth=f1(cov["all moves"].iloc[-1] / cov["all moves"].iloc[0]))

bp = t("basic_properties")
for layer, key in [("paid", "Paid"), ("movement", "Move")]:
    b = bp[bp.layer == layer]
    M[f"{key}Nmin"], M[f"{key}Nmax"] = f0(b.N.min()), f0(b.N.max())
    M[f"{key}Lmin"], M[f"{key}Lmax"] = f0(b.L.min()), f0(b.L.max())
    M[f"{key}AssortMin"], M[f"{key}AssortMax"] = f2(b.assortativity.min()), f2(b.assortativity.max())
    M[f"{key}AssortZmin"], M[f"{key}AssortZmax"] = f1(b.assortativity_z.min()), f1(b.assortativity_z.max())
    M[f"{key}RecipZmin"], M[f"{key}RecipZmax"] = f1(b.reciprocity_z.min()), f1(b.reciprocity_z.max())
    M[f"{key}PathMin"], M[f"{key}PathMax"] = f1(b.avg_path.min()), f1(b.avg_path.max())
    M[f"{key}GiantMin"], M[f"{key}GiantMax"] = pct(b.giant_frac.min()), pct(b.giant_frac.max())
    M[f"{key}DensMax"] = f"{b.density.max():.4f}"
M["PaidDensPct"] = pct(bp.density.max(), 2)
pl = t("powerlaw_fits")
M.update(PLRmin=f1(pl.R_pl_vs_ln.min()), PLRmax=f1(pl.R_pl_vs_ln.max()), PLpmax=f"{np.ceil(pl.p.max() * 1000) / 1000:.3f}")
ac = t("assortativity_check", index_col=0)
M.update(AssortAllLast=f2(ac["all clubs"].iloc[-1]), AssortAllPeak=f2(ac["all clubs"].max()),
         AssortNoSaudiLast=f2(ac["without Saudi clubs"].iloc[-1]),
         AssortTrackedMin=f2(ac["tracked clubs only"].min()), AssortTrackedMax=f2(ac["tracked clubs only"].max()))
# structural constraints of the Table 1 networks (src/structural_constraints.py; giant components)
from structural_constraints import CAP, N_ER, N_RANDOM, PATIENCE  # noqa: E402  (settings used)
neg2 = lambda x: f2(x).replace("-", "\\textminus{}")
neg3 = lambda x: f3(x).replace("-", "\\textminus{}")
zm = t("assort_range")
sw = t("small_world")
for layer, key in [("paid", "Paid"), ("movement", "Move")]:
    z = zm[zm.layer == layer]
    M[f"{key}GcAssortMin"], M[f"{key}GcAssortMax"] = neg3(z.r.min()), neg3(z.r.max())
    M[f"{key}RminLo"], M[f"{key}RminHi"] = neg2(z.r_min.min()), neg2(z.r_min.max())
    M[f"{key}RmaxLo"], M[f"{key}RmaxHi"] = neg2(z.r_max.min()), neg2(z.r_max.max())
    M[f"{key}RrandLo"], M[f"{key}RrandHi"] = neg2(z.r_rand.min()), neg2(z.r_rand.max())
    M[f"{key}RposMin"], M[f"{key}RposMax"] = f2(z.position.min()), f2(z.position.max())
    M[f"{key}RposRandMin"], M[f"{key}RposRandMax"] = f2(z.position_rand.min()), f2(z.position_rand.max())
    _zr = (z.r - z.r_rand) / z.r_rand_sd
    M[f"{key}RrandZmin"], M[f"{key}RrandZmax"] = f1(_zr.min()), f1(_zr.max())
    s_ = sw[sw.layer == layer]
    M[f"{key}SwPathRatioMin"], M[f"{key}SwPathRatioMax"] = f2(s_.path_ratio.min()), f2(s_.path_ratio.max())
    M[f"{key}SwPathErMin"], M[f"{key}SwPathErMax"] = f2(s_.avg_path_er.min()), f2(s_.avg_path_er.max())
    M[f"{key}SwPathLnMin"], M[f"{key}SwPathLnMax"] = f2(s_.avg_path_analytic.min()), f2(s_.avg_path_analytic.max())
    M[f"{key}SwClustRatioMin"], M[f"{key}SwClustRatioMax"] = f1(s_.clustering_ratio.min()), f1(s_.clustering_ratio.max())
zp = zm[zm.layer == "paid"].set_index("season").position
M.update(PaidRposSixteen=f2(zp[2016]), PaidRposSeventeen=f2(zp[2017]),
         PaidRposTwoTwo=f2(zp[2022]), PaidRposTwoThree=f2(zp[2023]),
         ZmPatience=f0(PATIENCE), ZmCap=f0(CAP), ZmNRand=f0(N_RANDOM), SwNEr=f0(N_ER))

# --- Part A: Neymar ----------------------------------------------------------------------
ns = series("neymar_summary")
M.update(NeyClubs=f0(ns["cascade_clubs"]), NeyLeagues=f0(ns["cascade_leagues"]),
         NeyClubsSmall=f0(ns["cascade_clubs_under_1m"]), NeyMult=f2(ns["cascade_multiplier"]), NeyRecirc=f0(ns["cascade_recirculated_m"]),
         NeyBaseN=f0(ns["baseline_n"]), NeyPctClubs=pctile(ns["resid_pct_clubs"]), NeyPctMoney=pctile(ns["resid_pct_money"]),
         NeyElast=f2(ns["baseline_fee_elasticity"]),
         NeyPlaceboP=f2(ns["placebo_p"]), NeyPlaceboMean=f3(ns["placebo_mean"]), NeyPlaceboSd=f3(ns["placebo_sd"]),
         NeyDidN=f0(ns["n_did"]))
es = series("cascade_elite_share")
M.update(NeyBigShare=pct(es["neymar_big5_share"]), NeyBigShareTwo=pct(es["neymar_big5_share_steps12"]),
         BaseBigShare=pct(es["baseline_median"]), NeyBigPct=pctile(es["neymar_percentile"]))
rb_ = series("record_before_neymar")
M.update(PrevRecordM=f0(rb_["fee_m"]), PrevRecordPlayer=str(rb_["player"]), PrevRecordMultiple=f1(rb_["neymar_multiple"]),
         FeesSixteen=f1(cov.loc["16/17", "fees (EUR bn)"]), FeesSeventeen=f1(cov.loc["17/18", "fees (EUR bn)"]))
hop = t("neymar_cascade_per_hop", index_col=0)
M.update(NeyHopOneM=f0(hop.loc[1, "eur_m"]), NeyHopTwoM=f0(hop.loc[2, "eur_m"]), NeyHopThreeM=f0(hop.loc[3, "eur_m"]),
         NeyHopTwoClubs=f0(hop.loc[2, "clubs"]))
did = t("neymar_did", index_col=0)
for out, key in [("log premium (fee / market value)", "Prem"), ("log fee", "Fee")]:
    r = did[did.outcome == out]
    for row, rk in [("near_post", "Near"), ("mid_post", "Mid")]:
        x = r.loc[row]
        M[f"Did{key}{rk}"] = sgn(x.coef)
        M[f"Did{key}{rk}CI"] = f"[{x.ci_low:+.2f}, {x.ci_high:+.2f}]".replace("-", "\\textminus{}")
        M[f"Did{key}{rk}P"] = f2(x.p)
sensitivity = t("neymar_did_sensitivity")
premium = sensitivity[sensitivity.outcome.eq("log_premium")].set_index(["sample", "term"])
for sample, tag in [("exclude Neymar transfer", "NoSeed"),
                    ("buyers in pre-event graph", "Observed"), ("both restrictions", "Both")]:
    for term, band in [("near_post", "Near"), ("mid_post", "Mid")]:
        row = premium.loc[(sample, term)]
        M[f"Did{tag}{band}"] = sgn(row.coef)
        M[f"Did{tag}{band}CI"] = f"[{sgn(row.ci_low)}, {sgn(row.ci_high)}]"
M.update(DidOrderedPrem=f2(premium.loc[("baseline", "near_post"), "ordered_p"]),
         DidOrderedFee=f2(sensitivity.loc[(sensitivity.outcome == "log_fee") &
                                         (sensitivity["sample"] == "baseline"), "ordered_p"].iloc[0]),
         DidRestrictedN=f0(premium.loc[("both restrictions", "near_post"), "n"]))
ec = t("elite_core_by_season").set_index("season")
M.update(RcPre=f2(ec.loc[2016, "rc20_norm"]), RcNey=f2(ec.loc[2017, "rc20_norm"]), RcPost=f2(ec.loc[2018, "rc20_norm"]),
         GiniNey=f3(ec.loc[2017, "gini_in"]), GiniPre=f3(ec.loc[2016, "gini_in"]), GiniPost=f3(ec.loc[2018, "gini_in"]),
         GiniMaxSeason=lab(int(ec.gini_in.idxmax())))
fs = t("cascade_fee_sensitivity", index_col=0)
M.update(NeyMultCou=f2(fs.loc["Coutinho = €160m", "multiplier"]))

# --- Part B: Ronaldo ---------------------------------------------------------------------
ss = series("saudi_summary")
M.update(SauPaidBn=f2(ss["saudi_paid_bn"]), SauShareIncome=pct(float(ss["share_of_non_saudi_income"]), 1),
         SauLag=f0(ss["lag_months_after_ronaldo"]),
         SauLagWord=["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][int(ss["lag_months_after_ronaldo"])], SauJanFees=f1(ss["jan2023_fees_m"]), SauJanMoves=f0(ss["jan2023_moves"]),
         SauJulAugFees=f0(ss["julaug2023_fees_m"]), SauJulAugMoves=f0(ss["julaug2023_moves"]))
pf = t("saudi_pif4_spending", index_col=0)
M.update(PifTwoTwoM=f0(pf.loc[2022, "pif4_m"]), PifTwoThreeM=f0(pf.loc[2023, "pif4_m"]),
         PifTwoThreeShare=pct(pf.loc[2023, "pif4_share"]), PifTwoFiveShare=pct(pf.loc[2025, "pif4_share"]))
fl = t("league_flows_sink_index")
sa = fl[fl.league == "Saudi Pro League"].set_index("season")
M.update(SauInTwoThree=f0(sa.loc[2023, "fees_in_m"]), SauOutTwoThree=f1(sa.loc[2023, "fees_out_m"]),
         SauSinkTwoThree=f3(sa.loc[2023, "sink_fees"]), SauSinkTwoFour=f2(sa.loc[2024, "sink_fees"]),
         SauSinkTwoFive=f2(sa.loc[2025, "sink_fees"]), SauOutTwoFive=f0(sa.loc[2025, "fees_out_m"]),
         SauInTwoFive=f0(sa.loc[2025, "fees_in_m"]), SauInTwoTwo=f0(sa.loc[2022, "fees_in_m"]),
         SauInEighteen=f0(sa.loc[2018, "fees_in_m"]))
ag = t("saudi_ages", index_col=0)
M.update(SauAgeInTwoThree=f1(ag.loc["23/24", "median_age_in"]), SauAgeInTwoFive=f1(ag.loc["25/26", "median_age_in"]),
         SauAgeOutTwoFour=f1(ag.loc["24/25", "median_age_out"]), SauAgeOutTwoFive=f1(ag.loc["25/26", "median_age_out"]))
ow = t("onward_transfer_rates")
o23 = ow[ow.season == 2023].set_index("league").onward_24m
M.update(OnwardSau=pct(o23["Saudi Pro League"]), OnwardPL=pct(o23["Premier League"]), OnwardTR=pct(o23["Süper Lig"]),
         OnwardMLS=pct(o23["MLS"]))
lr = t("league_ranks")
sr = lr[lr.league == "Saudi Pro League"].set_index("season")
M.update(NLeagues=f0(lr.n_leagues.median()),
         SauSpendRankPre=ordinal(sr.loc[2022, "spending_rank"]), SauSpendRankTwoThree=ordinal(sr.loc[2023, "spending_rank"]),
         SauSpendRankTwoFour=ordinal(sr.loc[2024, "spending_rank"]), SauSpendRankTwoFive=ordinal(sr.loc[2025, "spending_rank"]),
         SauBtRankPre=ordinal(sr.loc[2022, "betweenness_rank"]), SauBtRankTwoThree=ordinal(sr.loc[2023, "betweenness_rank"]),
         SauBtBest=ordinal(sr.loc[:2022, "betweenness_rank"].min()),
         SauBtRankTwoFour=ordinal(sr.loc[2024, "betweenness_rank"]), SauBtRankTwoFive=ordinal(sr.loc[2025, "betweenness_rank"]),
         # spending rank range in the seasons before the surge: 2019/20-2021/22 and 2019/20-2022/23
         SauSpendRankEarly=ordinal(sr.loc[2019:2021, "spending_rank"].min()) + "--" + ordinal(sr.loc[2019:2021, "spending_rank"].max()),
         SauSpendRankEighteen=ordinal(sr.loc[2018, "spending_rank"]),
         SauSpendRankPeak=ordinal(sr.loc[2018, "spending_rank"]),
         SauSpendRankFourPre=ordinal(sr.loc[2019:2022, "spending_rank"].min()) + "--" + ordinal(sr.loc[2019:2022, "spending_rank"].max()))
cm = t("saudi_communities", index_col=0)
M.update(ImSauMainPreMin=pct(cm.loc[["neymar_pre", "neymar_post", "ronaldo_pre"], "im_saudi_in_main_module"].min()),
         ImSauMainPreMax=pct(cm.loc[["neymar_pre", "neymar_post", "ronaldo_pre"], "im_saudi_in_main_module"].max()),
         ImSauMainPost=pct(cm.loc["ronaldo_post", "im_saudi_in_main_module"]),
         ImSauModShare=pct(cm.loc["ronaldo_post", "im_module_share_saudi"]),
         ImSauModSize=f0(cm.loc["ronaldo_post", "im_module_size"]),
         LvSauMainPost=pct(cm.loc["ronaldo_post", "lv_saudi_in_main_module"]),
         LvSauModSize=f0(cm.loc["ronaldo_post", "lv_module_size"]))
ims = t("infomap_seed_stability").groupby("window").saudi_in_main_module.agg(["min", "max"])
M.update(ImSeedPreLo=pct(ims.loc["ronaldo_pre", "min"]), ImSeedPreHi=pct(ims.loc["ronaldo_pre", "max"]),
         ImSeedPostLo=pct(ims.loc["ronaldo_post", "min"]), ImSeedPostHi=pct(ims.loc["ronaldo_post", "max"]))
_rng = lambda lo, hi: lo if lo == hi else f"{lo[:-2]}--{hi}"   # "86--90%"; "80%" rather than "80%--80%"
M.update(ImSeedPreRange=_rng(M["ImSeedPreLo"], M["ImSeedPreHi"]), ImSeedPostRange=_rng(M["ImSeedPostLo"], M["ImSeedPostHi"]))
lvs = t("louvain_seed_stability", index_col=0)
M.update(LvSeedLo=pct(lvs.saudi_in_main_community.min()), LvSeedHi=pct(lvs.saudi_in_main_community.max()))
mc = t("saudi_missing_clubs", index_col=0)
M.update(MissShareTwoThree=pct(mc.loc[2023, "missing_share"], 1), MissShareTwoTwo=pct(mc.loc[2022, "missing_share"]))
# 2022/23 Saudi spending rank if the clubs missing from the current 21-club roster are added back
_cl = pd.read_csv(TAB.parent / "data" / "processed" / "transfers_clean.csv.gz")
_lg = pd.read_csv(TAB.parent / "data" / "processed" / "clubs.csv").set_index("club_id").league.to_dict()
_all_clean = _cl
_d = _cl[_cl.paid & (_cl.season == 2022)].copy()
_d["sl"] = _d.src.map(lambda c: _lg.get(c, "U")); _d["dl"] = _d.dst.map(lambda c: _lg.get(c, "U"))
_sp = _d[(_d.sl != _d.dl) & (_d.dl != "U")].groupby("dl").fee.sum() / 1e6
_sa = _sp["SA1"] + mc.loc[2022, "missing_clubs_paid_m"]
M.update(SauRankPreWithMissing=ordinal((_sp.drop("SA1") > _sa).sum() + 1))
dl = t("saudi_dependency_by_league", index_col=0)
M.update(DepPLm=f0(dl.loc["GB1", "from_saudi_m"]), DepPLshare=pct(dl.loc["GB1", "saudi_share"]),
         DepPOshare=pct(dl.loc["PO1", "saudi_share"]), DepRUshare=pct(dl.loc["RU1", "saudi_share"]))
dc = t("saudi_dependency_top_clubs", index_col=0)
for club, key in [("Aston Villa", "Villa"), ("Liverpool", "Liv"), ("Porto", "Porto"), ("Zenit S-Pb", "Zenit")]:
    if club in dc.index:
        M[f"Dep{key}"] = pct(dc.loc[club, "saudi_share"])
rm = t("saudi_removal", index_col=0)
giant = rm.loc["giant_frac"]
path = rm.loc["avg_path"]
M.update(RemZGiant=f2(giant.z), RemZPath=f2(path.z),
         RemGiantChange=sgn(100 * (giant["Saudi removed"] - giant.intact)),
         RemGiantNull=sgn(100 * (giant["null mean (matched)"] - giant.intact)),
         RemPathChange=sgn(path["Saudi removed"] - path.intact, 3),
         RemPathNull=sgn(path["null mean (matched)"] - path.intact, 3),
         RemClubs=f0(giant["clubs removed"]), RemDraws=f0(giant["null draws"]))
ties = t("saudi_tie_turnover").set_index("season")
post_ties = ties.loc["23/24"]
M.update(TieClubs=f0(post_ties.fixed_clubs), TieSaudi=f0(post_ties.fixed_saudi_clubs),
         TiePre=f0(ties.loc["22/23", "ties"]), TiePost=f0(post_ties.ties),
         TieNew=f0(post_ties.new), TieRepeat=f0(post_ties["repeat"]),
         TiePersist=f0(post_ties.new_present_next),
         TieNewPre=f0(ties.loc["22/23", "new"]), TiePersistPre=f0(ties.loc["22/23", "new_present_next"]),
         TieOtherPct=pct(post_ties.other_new_present_next / post_ties.other_new))
ch = t("china_vs_saudi")
_c16 = ch[ch.league.str.startswith("China") & (ch.season == "16/17")].iloc[0]
M.update(ChinaIn=f0(_c16.fees_in_m), ChinaSink=f2(_c16.sink_index),
         ChinaPeak=f0(ch[ch.league.str.startswith("China")].fees_in_m.max()),
         SaudiPeak=f0(ch[ch.league.str.startswith("Saudi")].fees_in_m.max()),
         ChinaSinkMin=f"{ch[ch.league.str.startswith('China') & ch.season.isin(['15/16', '16/17', '17/18'])].sink_index.min():.2f}")

bs = t("bootstrap_saudi", index_col=[0, 1])
def ci_rank(season, metric):
    r = bs.loc[(season, metric)]
    return f"{ordinal(r.ci_low)}--{ordinal(r.ci_high)}"
M.update(BsSpendTwoTwo=ci_rank("22/23", "spending_rank"), BsSpendTwoThree=ci_rank("23/24", "spending_rank"),
         BsBtTwoTwo=ci_rank("22/23", "betweenness_rank"),
         BsBtTwoThree=ci_rank("23/24", "betweenness_rank"),
         BsSinkTwoThree=f"{bs.loc[('23/24', 'sink_index'), 'ci_low']:.3f}--{bs.loc[('23/24', 'sink_index'), 'ci_high']:.3f}",
         BsSinkTwoFive=f"{bs.loc[('25/26', 'sink_index'), 'ci_low']:.2f}--{bs.loc[('25/26', 'sink_index'), 'ci_high']:.2f}",
         BsB="300")
bo = t("bootstrap_onward", index_col=0)
M.update(OnwardSauCI=f"{100 * bo.loc['Saudi Pro League', 'ci_low']:.0f}--{100 * bo.loc['Saudi Pro League', 'ci_high']:.0f}\\%",
         OnwardPLCI=f"{100 * bo.loc['Premier League', 'ci_low']:.0f}--{100 * bo.loc['Premier League', 'ci_high']:.0f}\\%")
csn = t("cascade_sensitivity", index_col=0)
M.update(CasPctMin=pctile(csn.percentile_reach.min()), CasPctMax=pctile(csn.percentile_reach.max()),
         CasMonMin=pctile(csn.percentile_money.min()), CasMonMax=pctile(csn.percentile_money.max()),
         CasNConfigs=f0(len(csn)), CasMultMin=f2(csn.multiplier.min()), CasMultMax=f2(csn.multiplier.max()))
fd = t("did_fake_dates", index_col=0)
M.update(FakeSigCoef=sgn(fd.loc["21/22", "near_post"]), FakeSigP=f3(fd.loc["21/22", "p"]),
         FakeN=f0((~fd.real_event).sum()))
_real = fd[fd.real_event].iloc[0]
M.update(FakeNSig=f0(((~fd.real_event) & (fd.p < 0.05)).sum()),
         DidPremNearMaxPct=f"{100 * (np.exp(_real.ci_high) - 1):.0f}\\%")   # largest premium rise the CI allows
spf = t("saudi_player_flows").iloc[0]
M.update(SauPlayersIn=f0(spf.players_in), SauPlayersOut=f0(spf.players_out),
         SauOutWithFee=f0(spf.players_out_with_fee), SauFeesOutM=f0(spf.fees_out_eur_m),
         SauFeesInM=f0(spf.fees_in_eur_m))
sst = t("null_seed_stability")
M.update(SeedModTwoThreeMin=f2(sst[sst.season == "23/24"].modularity_z.min()),
         SeedModTwoThreeMax=f2(sst[sst.season == "23/24"].modularity_z.max()))

ln = t("league_network_summary").set_index("window")
M.update(NetSaInPre=f0(ln.loc["before", "saudi_in_links"]), NetSaInPost=f0(ln.loc["after", "saudi_in_links"]),
         NetSaOutPre=f0(ln.loc["before", "saudi_out_links"]), NetSaOutPost=f0(ln.loc["after", "saudi_out_links"]),
         NetSaSpendPre=f0(ln.loc["before", "saudi_spend_m"]), NetSaSpendPost=f0(ln.loc["after", "saudi_spend_m"]))
M.update(NetOtherNodes=f0(ln.loc["after", "league_nodes"] - 1))   # without the Saudi node itself

# --- Part C: comparison --------------------------------------------------------------------
st = t("shock_step_tests")
def stp(metric, event):
    r = st[(st.metric == metric) & (st.event == event)].iloc[0]
    return r
for metric, key in [("gini_spending", "Gini"), ("non_big5_buyer_share", "NonBig"), ("log_fees", "Fees"),
                    ("modularity_x", "Mod"), ("clustering_x", "Clust"), ("big5_seller_share", "BigSell"),
                    ("reciprocity_x", "Recip"), ("rich_club20_x", "Rich"), ("giant_frac_x", "Giant")]:
    for ev in ["Neymar", "Ronaldo"]:
        r = stp(metric, ev)
        M[f"Step{key}{ev}"] = sgn(r.delta_std, 1)
        M[f"Rank{key}{ev}"] = f0(r.rank_of_9)
cl = t("shock_classification").set_index(["event", "kind"])
for ev in ["Neymar", "Ronaldo"]:
    for kind, k in [("money", "Money"), ("topology", "Topo")]:
        M[f"Moved{k}{ev}"] = f0(cl.loc[(ev, kind), "moved"])
        M[f"N{k}"] = f0(cl.loc[(ev, kind), "metrics"])
for ev in ["Neymar", "Ronaldo"]:
    M[f"MovedAll{ev}"] = f0(cl.loc[(ev, "money"), "moved"] + cl.loc[(ev, "topology"), "moved"])
cal = t("shock_calibration", index_col=0)
# Each metric "moves" at two of the nine dates, so an average date has about 2/9 of all metrics moving.
M["ChanceMoved"] = f"{cal.moved_total.mean():.1f}"
M.update(CalNeyTopoRank=f0(cal.loc["17/18", "topology_rank_among_dates"]),
         CalSauTopoRank=f0(cal.loc["23/24", "topology_rank_among_dates"]))
M.update(CalNeyTopoOrd=ordinal(cal.loc["17/18", "topology_rank_among_dates"]),
         CalSauTopoOrd=ordinal(cal.loc["23/24", "topology_rank_among_dates"]))
top = cal.moved_topology.idxmax()
M.update(CalTopDate="20" + top, CalTopDateTopo=f0(cal.loc[top, "moved_topology"]))
td = t("step_top_date_attribution").set_index("metric")
assert td.date.iloc[0] == top
M.update(AttTopAssortAll=sgn(td.loc["assortativity_x", "all clubs"], 2),
         AttTopAssortNoSa=sgn(td.loc["assortativity_x", "Saudi clubs removed"], 2))
att = t("saudi_attribution")
def att_step(col, net):
    y = att[att.network == net].set_index("season")[col]
    return y.loc[[2023, 2024]].mean() - y.loc[[2021, 2022]].mean()
M.update(AttModAll=sgn(att_step("modularity_x", "all clubs"), 3), AttModNoSa=sgn(att_step("modularity_x", "Saudi clubs removed"), 3),
         AttClAll=sgn(att_step("clustering_x", "all clubs"), 3), AttClNoSa=sgn(att_step("clustering_x", "Saudi clubs removed"), 3),
         AttNbAll=f"{100 * att_step('non_big5_buyer_share', 'all clubs'):+.1f}",
         AttNbNoSa=f"{100 * att_step('non_big5_buyer_share', 'Saudi clubs removed'):+.1f}")

# --- Validation ----------------------------------------------------------------------------
fv = t("fifa_validation", index_col=0)
r_p, _ = stats.pearsonr(fv.dataset_intl_eur_bn, fv.FIFA_usd_bn)
r_s, _ = stats.spearmanr(fv.dataset_intl_eur_bn, fv.FIFA_usd_bn)
M.update(FifaR=f3(r_p), FifaRho=f2(r_s), FifaN=f0(len(fv)),
         FifaYoyDs=f2(fv.loc[2023, "dataset_intl_eur_bn_yoy"]), FifaYoyFifa=f2(fv.loc[2023, "FIFA_usd_bn_yoy"]),
         FifaRatioMin=pct(fv.ratio_intl_to_fifa.min()), FifaRatioMax=pct(fv.ratio_intl_to_fifa.max()))
_fy = fv[["dataset_intl_eur_bn_yoy", "FIFA_usd_bn_yoy"]].dropna()  # changes between consecutive available years
M.update(FifaRYoy=f3(stats.pearsonr(_fy.dataset_intl_eur_bn_yoy, _fy.FIFA_usd_bn_yoy)[0]), FifaNYoy=f0(len(_fy)))
fsa = t("fifa_validation_saudi", index_col=0)
M.update(FifaSaDsTwoTwo=f1(fsa.loc["2022", "dataset_eur_m"]), FifaSaDsTwoThree=f0(fsa.loc["2023", "dataset_eur_m"]),
         FifaSaGrowthDs=f0(fsa.loc["growth 2023/2022", "dataset_eur_m"]),
         FifaSaGrowthFifa=f0(fsa.loc["growth 2023/2022", "FIFA_usd_m"]),
         FifaSaCoverTwoTwo=pct(fsa.loc["2022", "dataset_eur_m"] / fsa.loc["2022", "FIFA_usd_m"]))
rb = t("robustness_headlines", index_col=0)
_rk = lambda col, row: int(rb.loc[row, col].split("(")[1].rstrip(")"))
_val = lambda col, row: float(rb.loc[row, col].split(" ")[0])
_gini, _mod = "Neymar: Gini step (rank/9)", "Ronaldo: modularity step (rank/9)"
_bal, _trk = "Balanced panel (≥10 seasons)", "Tracked clubs only"
M.update(RobGiniRankBase=ordinal(_rk(_gini, "Baseline")), RobGiniRankTracked=ordinal(_rk(_gini, _trk)), RobGiniRankBal=ordinal(_rk(_gini, _bal)),
         RobModBase=f"{_val(_mod, 'Baseline'):+.3f}", RobModBal=f"{_val(_mod, _bal):+.3f}",
         RobModRankBal=ordinal(_rk(_mod, _bal)),
         RobNbRankBal=ordinal(_rk("Ronaldo: non-Big-5 share step (rank/9)", _bal)),
         RobModFirstN=["zero", "one", "two", "three", "four", "five", "six"][sum(_rk(_mod, r) == 1 for r in rb.index)],
         RobSpendRankMin=ordinal(rb["Saudi spending rank 23/24"].min()),
         RobSpendRankMax=ordinal(rb["Saudi spending rank 23/24"].max()))

# --- Significant change: size >= 5%, rank <= 2 of 9, robust on tracked-only and balanced panel ----
sg = t("significance_calibrated")  # notebook 05's robustness filter + notebook 14's calibrated p and q
SIG_LABEL = {"log_fees": "Total fees", "gini_spending": "Gini of spending",
             "top20_buyer_share": "Top-20 buyers' share", "non_big5_buyer_share": "Share spent outside the Big-5", "big5_seller_share": "Share received by the Big-5",
             "reciprocity_x": "Two-way trading (reciprocity)", "clustering_x": "Clustering", "modularity_x": "Modularity",
             "assortativity_x": "Assortativity", "rich_club20_x": "Rich club", "avg_path_x": "Path length", "giant_frac_x": "Giant-component share"}
assert set(sg.metric) <= set(SIG_LABEL), set(sg.metric) - set(SIG_LABEL)
_sig = lambda ev, kind: int(sg[(sg.event == ev) & (sg.kind == kind)].significant.sum())
_num = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
M.update(SigMoneyNeymar=_num[_sig("Neymar", "money")], SigTopoNeymar=_num[_sig("Neymar", "topology")],
         SigMoneyRonaldo=_num[_sig("Ronaldo", "money")], SigTopoRonaldo=_num[_sig("Ronaldo", "topology")],
         SigCandidates=_num[len(sg)], SigTotal=_num[int(sg.significant.sum())])
_sr = lambda ev, m: sg[(sg.event == ev) & (sg.metric == m)].iloc[0]
_pc = lambda x, d=0: f"{100 * x:+.{d}f}\\%".replace("-", "\\textminus{}")
# placebo: the same rule applied at every candidate date (notebook 05)
_pl = t("significance_all_dates")
_np = int(_pl.passes.sum())
M.update(PlaceboPasses=_num[_np] if _np <= 10 else f0(_np))
M["SigTotalCap"] = M["SigTotal"].capitalize()
_mp = t("metric_panels").set_index(["network", "season"])
_cl = _mp.loc["no_saudi", "clustering_raw"]
M["ClNoSaPct"] = _pc(_cl[[2023, 2024]].mean() / _cl[[2021, 2022]].mean() - 1)
M.update(SigModPct=_pc(_sr('Ronaldo', 'modularity_x')['pct_change']),
         SigGiantPct=_pc(_sr('Ronaldo', 'giant_frac_x')['pct_change'], 1),
         TopTwentyFall=pct(-_sr('Ronaldo', 'top20_buyer_share')['pct_change']),
         SigGiantRankTracked=ordinal(_sr("Ronaldo", "giant_frac_x").rank_tracked),
         SigGiantRankBal=ordinal(_sr("Ronaldo", "giant_frac_x").rank_balanced),
         SigGiniPct=_pc(_sr('Neymar', 'gini_spending')['pct_change'], 1))
rp = t("reciprocated_pairs", index_col=0)
M.update(RecipPairsSixteen=f0(rp.loc[2016, "baseline"]), RecipPairsSeventeen=f0(rp.loc[2017, "baseline"]),
         RecipPairsEighteen=f0(rp.loc[2018, "baseline"]),
         RecipPairsBalSixteen=f0(rp.loc[2016, "balanced"]), RecipPairsBalSeventeen=f0(rp.loc[2017, "balanced"]),
         RecipSameLeagueSeventeen=f0(rp.loc[2017, "same_league_baseline"]))
ga = t("giant_saudi_attribution").set_index("network")
M.update(GiantNoSaPct=_pc(ga.loc['Saudi clubs removed', 'pct_change'], 1))

# --- rich-club spectrum (notebook 04) and reciprocated pairs at Neymar's date (notebook 05) ---
rcs = t("rich_club_summary").set_index("window")
chg = []
for ev, pre, post in [("Ney", "neymar_pre", "neymar_post"), ("Sau", "ronaldo_pre", "ronaldo_post")]:
    for n, key in [(50, "Fifty"), (100, "Hundred")]:
        a, b = rcs.loc[pre, f"rho_top{n}"], rcs.loc[post, f"rho_top{n}"]
        M[f"Rc{ev}{key}Pre"], M[f"Rc{ev}{key}Post"] = f2(a), f2(b)
        chg.append(abs(b / a - 1))
M["RcMaxChangePct"] = pct(max(chg), 1)
M["RcTopFallSau"] = pct(1 - rcs.loc["ronaldo_post", "rho_top25"] / rcs.loc["ronaldo_pre", "rho_top25"])
M["LvSauShare"] = pct(t("saudi_communities").set_index("window").loc["ronaldo_pre", "lv_saudi_in_main_module"])
M["SauRichHundred"] = f0(rcs.loc["ronaldo_post", "saudi_top100"])
M["SauRichTwoHundred"] = f0(rcs.loc["ronaldo_post", "saudi_top200"])
rp17 = t("reciprocated_pairs_2017")
M["RecipFundedSeventeen"] = f0(rp17.neymar_funded.sum())
M["RecipDortmundSeventeen"] = f0(((rp17.club_a == "Dortmund") | (rp17.club_b == "Dortmund")).sum())
M["RecipItalySeventeen"] = f0(((rp17.league_a == "IT1") & (rp17.league_b == "IT1")).sum())
ws = t("rich_club_weighted_steps").set_index(["metric", "event"])
_ws = lambda m, ev, c: ws.loc[(m, ev), c]
M.update(WrcSauPre=f2(_ws("rho_w50_all", "Ronaldo", "pre")), WrcSauPost=f2(_ws("rho_w50_all", "Ronaldo", "post")),
         WrcSauPct=sgn(100 * _ws("rho_w50_all", "Ronaldo", "pct_change"), 0),
         WrcSauRankOrd=ordinal(_ws("rho_w50_all", "Ronaldo", "rank_of_9")),
         WrcSauNoSaPct=sgn(100 * _ws("rho_w50_no_saudi", "Ronaldo", "pct_change"), 0),
         WrcNeyPct=sgn(100 * _ws("rho_w50_all", "Neymar", "pct_change"), 0))

# --- why a sink: resale model with the market as the null (notebook 08) ---------------------
def pval(p):
    return "p<0.0001" if p < 1e-4 else f"p={p:.2f}" if p >= 0.01 else f"p={p:.3f}"


rm = t("saudi_resale_model").set_index(["basis", "model"])
for basis, k in [("purchases", "Res"), ("departures", "Dep")]:
    full, avg, age = rm.loc[(basis, "full")], rm.loc[(basis, "market average")], rm.loc[(basis, "age")]
    M.update({f"{k}N": f0(full.n), f"{k}Obs": f0(full.observed),
              f"{k}ObsCI": f"{full.observed_lo:.0f}--{full.observed_hi:.0f}",
              f"{k}Exp": f1(full.expected), f"{k}ExpCI": f"{full.expected_lo:.1f}--{full.expected_hi:.1f}",
              f"{k}ExpAvg": f1(avg.expected), f"{k}ExpAge": f1(age.expected),
              f"{k}P": pval(full.p_null), f"{k}MarketRate": pct(full.market_rate, 0),
              f"{k}NMarket": f0(full.n_market), f"{k}AgeSa": f1(full.median_age_saudi),
              f"{k}AgeMarket": f1(full.median_age_market)})
M["ResRatio"] = f"{rm.loc[('purchases', 'full'), 'observed'] / rm.loc[('purchases', 'full'), 'expected']:.2f}"
# --- temporal network: time-respecting reachability (notebook 09) -------------------------
tsr = t("temporal_reach_seasons")
tb = tsr[(tsr.net == "baseline") & (tsr.variant == "all")]
tm, tp = tb[tb.direction == "money"].set_index("season"), tb[tb.direction == "player"].set_index("season")
M.update(TrReachMin=pct(tm.t_reach.min(), 1), TrReachMax=pct(tm.t_reach.max(), 1),
         TrStaticMin=pct(tm.s_reach.min(), 0), TrStaticMax=pct(tm.s_reach.max(), 0),
         TrMoneyZPos=f0((tm.z_reach > 0).sum()), TrMoneyZTwo=f0((tm.z_reach > 2).sum()),
         TrPlayerZNeg=f0((tp.z_reach < 0).sum()), TrSeasons=f0(len(tm)))
_win = lambda y, a, b: y.loc[[a, b]].mean()
M["TrStaticSauPct"] = sgn(100 * (_win(tm.s_reach, 2023, 2024) / _win(tm.s_reach, 2021, 2022) - 1), 0)
tst = t("temporal_reach_steps").set_index(["direction", "variant", "metric", "event"])
for d, kd in [("money", "Mon"), ("player", "Pla")]:
    for ev, ke in [("Neymar", "Ney"), ("Ronaldo", "Sau")]:
        r = tst.loc[(d, "all", "t_reach", ev)]
        z = tst.loc[(d, "all", "z_reach", ev)]
        M[f"Tr{kd}{ke}Pct"] = sgn(100 * r.pct_change_reach, 0)
        M[f"Tr{kd}{ke}RawRank"] = f0(r["rank"])
        M[f"Tr{kd}{ke}ZRank"] = f0(z["rank"])
        M[f"Tr{kd}{ke}ZRankTr"] = f0(z.rank_tracked)
        M[f"Tr{kd}{ke}ZRankBal"] = f0(z.rank_balanced)
        M[f"Tr{kd}{ke}NoSaPct"] = sgn(100 * tst.loc[(d, "nonsa_without", "t_reach", ev)].pct_change_reach, 0)
_dates = tst.xs(("money", "all", "z_reach"), level=[0, 1, 2])
_top = _dates[_dates.index.str.startswith("date_") & (_dates["rank"] == 1)].index[0]
M["TrMonZTopDate"] = "20" + lab(int(_top.split("_")[1]))
ti = t("temporal_saudi_intermediary").set_index(["season", "direction"])
_tim = ti.xs("money", level="direction")
M.update(TiSauMonTwoThree=pct(ti.loc[(2023, "money"), "loss_saudi"], 1),
         TiSauPlaTwoThree=pct(ti.loc[(2023, "player"), "loss_saudi"], 1),
         TiNullMonTwoThree=pct(ti.loc[(2023, "money"), "loss_null_mean"], 0),
         TiNullPlaTwoThree=pct(ti.loc[(2023, "player"), "loss_null_mean"], 0),
         TiSauMonRange=f"{100 * _tim.loss_saudi.min():.1f}--{pct(_tim.loss_saudi.max(), 1)}",
         TiNullMonRange=f"{100 * _tim.loss_null_mean.min():.0f}--{pct(_tim.loss_null_mean.max(), 0)}",
         TiSauMax=pct(ti.loss_saudi.max(), 1), TiNullMeanMin=pct(ti.loss_null_mean.min(), 0),
         TiNullMeanMax=pct(ti.loss_null_mean.max(), 0), TiNullLoMin=pct(ti.loss_null_lo.min(), 0))

# --- sensitivity to window choices, and reciprocity near Neymar (notebook 11) --------------
sw = t("sensitivity_step_width").set_index(["k", "metric", "date"])
_rk1 = sw.loc[(1, "reciprocity_x", 2017)]
M.update(SwBigFiveKonePct=sgn(100 * sw.loc[(1, "big5_seller_share", 2017), "pct_change"], 0),
         SwRecipKoneRankBase=f0(_rk1.rank_baseline), SwRecipKoneRankTr=f0(_rk1.rank_tracked),
         SwRecipKoneRankBal=f0(_rk1.rank_balanced),
         SwDatesKthree=f0(sw.xs(3, level="k").n_dates.iloc[0]),
         SwTopKthreePct=sgn(100 * sw.loc[(3, "top20_buyer_share", 2017), "pct_change"], 0),
         SwNbKoneRankBal=ordinal(sw.loc[(1, "non_big5_buyer_share", 2023), "rank_balanced"]), SwDatesKone=f0(sw.xs(1, level="k").n_dates.iloc[0]),
         RobPerDate=f1(sw.xs(2, level="k").passes.sum() / sw.xs(2, level="k").n_dates.iloc[0]),
         RobAtNey=_num[int(sw.xs(2, level="k").query("date == 2017").passes.sum())],
         RobAtSau=_num[int(sw.xs(2, level="k").query("date == 2023").passes.sum())],
         SwPassesKtwo=f0(sw.xs(2, level="k").passes.sum()), SwPassesKthree=f0(sw.xs(3, level="k").passes.sum()))
tws_ = t("temporal_window_series")
_tb = tws_[(tws_.net == "baseline") & (tws_.direction == "money")]
_share = (_tb.z_reach > 0).groupby(_tb.scheme).mean()
M.update(TwCalMoneyPos=f0((_tb[_tb.scheme == "calendar"].z_reach > 0).sum()),
         TwCalN=f0((_tb.scheme == "calendar").sum()),
         TwOtherMoneyMin=pct(_share.drop("calendar").min(), 0), TwOtherMoneyMax=pct(_share.drop("calendar").max(), 0))
_tst = t("temporal_window_steps")
M["TwZCases"] = f0(len(_tst[(_tst.metric == "z_reach") & (_tst.event == "Ronaldo")]))
M["TwSaudiCases"] = f0(len(t("temporal_window_saudi")))
rf = t("reciprocity_funded_sales")
_ney = rf[rf.neymar].iloc[0]
_oth = rf[~rf.neymar & rf.excess_rise.notna()]
M.update(RfNeyPrev=f0(_ney.pairs_prev), RfNeyZ=f1(_ney.z),
         RfNeyPctile=pctile((_oth.excess_rise < _ney.excess_rise).mean()), RfN=f0(len(_oth)))

# --- other blockbusters (notebook 12) ------------------------------------------------------
att = t("blockbuster_attention")
_av = att.dropna(subset=["peak_excess"])
_paid = _av[_av.fee_m > 0]
_top10 = _av.nlargest(10, "peak_excess")
bc = t("blockbuster_cases").set_index(["player", "season"])
_c = {"Ney": ("Neymar", 2017), "RonJuv": ("Cristiano Ronaldo", 2018), "RonUtd": ("Cristiano Ronaldo", 2021),
      "Messi": ("Lionel Messi", 2021), "MbaRm": ("Kylian Mbappé", 2024)}
def kviews(x): return f0(x / 1e3) + "{,}000" if x < 1e6 else f"{x / 1e6:.1f} million"
M.update(BbCands=f0(len(att)), BbCandsAtt=f0(len(_av)), BbCandsMissing=f0(len(att) - len(_av)),
         BbCandsMissWord=["none", "one", "two", "three", "four"][len(att) - len(_av)],
         BbPaidN=f0(len(_paid)), BbRho=f2(stats.spearmanr(_paid.fee_m, _paid.peak_excess)[0]),
         BbTopTenFree=["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][int((_top10.fee_m == 0).sum())])
for k, key in _c.items():
    r = bc.loc[key]
    M[f"Bb{k}Rank"] = ordinal(r.attention_rank)
    M[f"Bb{k}Views"] = kviews(r.peak_excess)
    M[f"Bb{k}Near"] = sgn(r.did_near)
    M[f"Bb{k}NearCI"] = f"[{sgn(r.did_near_lo)}, {sgn(r.did_near_hi)}]"
    M[f"Bb{k}NearP"] = f3(r.did_near_p)
    M[f"Bb{k}PlaceboP"] = f2(r.did_placebo_p)
M.update(BbRonUtdFee=f0(bc.loc[_c["RonUtd"]].fee_m), BbRonJuvFee=f0(bc.loc[_c["RonJuv"]].fee_m),
         BbRonJuvMid=sgn(bc.loc[_c["RonJuv"]].did_mid), BbRonJuvMidPlaceboP=f2(bc.loc[_c["RonJuv"]].did_placebo_mid_p),
         BbRonJuvClubs=f0(bc.loc[_c["RonJuv"]].clubs_reached), BbRonJuvReachPctile=pctile(bc.loc[_c["RonJuv"]].reach_pctile),
         BbRonUtdClubs=f0(bc.loc[_c["RonUtd"]].clubs_reached),
         BbRonJuvRecipPrev=f0(bc.loc[_c["RonJuv"]].recip_pairs_prev), BbRonJuvRecip=f0(bc.loc[_c["RonJuv"]].recip_pairs),
         BbRonJuvRecipPctile=pctile(bc.loc[_c["RonJuv"]].recip_pctile),
         BbPlaceboTests=f0(2 * len(bc)),
         BbPlaceboBelowTen=f0((bc[["did_placebo_p", "did_placebo_mid_p"]] < 0.10).to_numpy().sum()))
_sw = t("sensitivity_step_width")
_b5 = _sw[(_sw.k == 2) & (_sw.metric == "big5_seller_share") & (_sw.date == 2021)].iloc[0]
M["BbBigFiveSellTwoOnePct"] = f1(abs(100 * _b5["pct_change"])) + "\\%"

# --- removal simulation: highest-degree clubs first (notebook 10) --------------------------
ats = t("attack_seasons")
ab = ats[ats.variant == "baseline"].set_index("season")
ast = t("attack_steps").set_index(["metric", "variant", "event"])
M.update(AtGiantZero=pct(ab.loc[2023, "giant0"], 0), AtGiantAttack=pct(ab.loc[2023, "giant_attack_fifth"], 0),
         AtGiantFail=pct(ab.loc[2023, "giant_failure_fifth"], 0),
         AtRAttackMin=f2(ab.R_attack.min()), AtRAttackMax=f2(ab.R_attack.max()),
         AtRFailMin=f2(ab.R_failure.min()), AtRFailMax=f2(ab.R_failure.max()),
         AtZNeyPre=sgn(ab.loc[2017, "z_R"], 1), AtZTwoTwo=sgn(ab.loc[2022, "z_R"], 1),
         AtZTwoFive=sgn(ab.loc[2025, "z_R"], 1),
         AtSaInTopMax=f0(ab.saudi_in_top.max()), AtSaBestRank=f0(ab.loc[2023, "saudi_best_rank"]),
         AtClubsTwoThree=f0(ab.loc[2023, "clubs"]), AtTopKTwoThree=f0(ab.loc[2023, "top_k"]))
for ev, ke in [("Neymar", "Ney"), ("Ronaldo", "Sau")]:
    r, z = ast.loc[("R_attack", "baseline", ev)], ast.loc[("z_R", "baseline", ev)]
    M[f"At{ke}Pct"] = sgn(100 * r.pct_change_R, 0)
    M[f"At{ke}RawRank"] = f0(r["rank"])
    M[f"At{ke}RawRankTr"] = f0(r.rank_tracked)
    M[f"At{ke}RawRankBal"] = f0(r.rank_balanced)
    M[f"At{ke}ZRank"] = f0(z["rank"])
    M[f"At{ke}ZRankTr"] = f0(z.rank_tracked)
    M[f"At{ke}ZRankBal"] = f0(z.rank_balanced)
    M[f"At{ke}NoSaZRank"] = f0(ast.loc[("z_R", "baseline_nosa", ev)]["rank"])
_az = ast.xs(("z_R", "baseline"), level=["metric", "variant"])
M["AtZTopDate"] = "20" + lab(int(_az[_az.index.str.startswith("date_")].delta.abs().idxmax().split("_")[1]))
M["DepRatio"] =f"{rm.loc[('departures', 'full'), 'observed'] / rm.loc[('departures', 'full'), 'expected']:.2f}"

# --- owners and agents (notebook 13) -------------------------------------------------------
_os = t("owner_fee_share").set_index("season")
_op = t("owner_premium").set_index("group")
_oc = t("owner_clubs").set_index("club")
_ag = series("agents_summary")
M.update(OwShareMin=pct(_os.loc[:2022, "gulf"].min()), OwShareMax=pct(_os.loc[:2022, "gulf"].max()),
         OwShareTwoThree=pct(_os.loc[2023, "gulf"]), OwShareTwoFive=pct(_os.loc[2025, "gulf"]),
         OwSauShareTwoThree=pct(_os.loc[2023, "saudi_state"]))
for g, k in [("state_big3", "Big"), ("saudi_state", "Sau"), ("private", "Priv"), ("cfg", "Cfg")]:
    r = _op.loc[g]
    M[f"Ow{k}Coef"] = sgn(r.coef)
    M[f"Ow{k}CI"] = f"[{sgn(r.lo)}, {sgn(r.hi)}]"
    M[f"Ow{k}P"] = ("=" + f3(r.p)) if r.p >= 0.001 else "<0.001"
    M[f"Ow{k}Ratio"] = f2(r.ratio) if r.ratio < 2 else f1(r.ratio)
    M[f"Ow{k}Moves"] = f0(r.moves)
    M[f"Ow{k}Clubs"] = f0(r.clubs)
for c, k in [("Man City", "City"), ("PSG", "Psg"), ("Newcastle United", "New")]:
    M[f"Ow{k}Sink"] = f2(_oc.loc[c, "sink"])
    M[f"Ow{k}Above"] = f0(_oc.loc[c, "elite_above"])
_sau = _oc[_oc.group == "saudi_state"]
_eu3 = _oc.loc[["Man City", "PSG", "Newcastle United"]]
M.update(OwSauSinkMin=f2(_sau.sink.min()), OwSauSinkMax=f2(_sau.sink.max()), OwSauClubs=f0(len(_sau)),
         OwSauAboveMax=["no", "one", "two", "three"][int(_sau.elite_above.max())],
         OwEliteN=f0(_oc.elite_n.max()), OwEliteMedMin=f2(_eu3.elite_median_sink.min()),
         OwEliteMedMax=f2(_eu3.elite_median_sink.max()),
         OwEuSinkMin=f2(_eu3.sink.min()), OwEuSinkMax=f2(_eu3.sink.max()))
for c, k in [("Newcastle United", "New"), ("UD Almería", "Alm"), ("Troyes", "Tro"), ("Bahia", "Bah"),
             ("Al-Qadsiah", "Qad"), ("Neom SC", "Neom")]:
    r = _oc.loc[c]
    M[f"Ow{k}RankPre"], M[f"Ow{k}RankPost"], M[f"Ow{k}League"] = f0(r.rank_pre), f0(r.rank_post), f0(r.n_league)
M.update(AgMoves=f0(_ag.moves), AgNamed=f0(_ag.named), AgFa=f0(_ag.fa), AgFamily=f0(_ag.family),
         AgMendes=f0(_ag.mendes), AgRaiola=f0(_ag.raiola), AgGulfN=f0(_ag.gulf_named), AgGulfFm=f0(_ag.gulf_fm),
         AgOtherN=f0(_ag.other_named), AgOtherFm=f0(_ag.other_fm), AgFisherP=f2(_ag.fisher_p))

# --- partners, planted shocks, cascade cut-off, study period (notebooks 07, 15 and 16) -----------
_pt = t("partners").query("layer == 'paid'").set_index(["network", "date"])
_ptb = _pt.loc["baseline"]
M.update(PartNey=pct(_ptb.loc[2017, "repeated"], 1), PartSau=pct(_ptb.loc[2023, "repeated"], 1),
         SurvNey=pct(_ptb.loc[2017, "survival"], 1), SurvSau=pct(_ptb.loc[2023, "survival"], 1),
         SurvMin=pct(_ptb.survival.min(), 1), SurvMax=pct(_ptb.survival.max(), 1),
         JacNey=pct(_ptb.loc[2017, "jaccard"], 1), JacSau=pct(_ptb.loc[2023, "jaccard"], 1),
         JacMin=pct(_ptb.jaccard.min(), 1), JacMax=pct(_ptb.jaccard.max(), 1),
         PartMin=pct(_ptb.repeated.min(), 1), PartMax=pct(_ptb.repeated.max(), 1),
         PartRatio=_num[round((_ptb.repeated / _ptb.repeated_null).loc[[2017, 2023]].mean())],
         MixSauAll=ordinal(_ptb.loc[2023, "rank_mixing"]), MixSauTr=ordinal(_pt.loc[("tracked", 2023), "rank_mixing"]), MixSauBal=ordinal(_pt.loc[("balanced", 2023), "rank_mixing"]),
         MixNeyAll=ordinal(_ptb.loc[2017, "rank_mixing"]))
_mv = t("partners").query("layer == 'movement' and date == 2023").set_index("network").rank_mixing
M["MixMvAll"] = ordinal(_mv.baseline)
_fu = t("fee_step_units").query("network == 'baseline'").set_index("date")
M.update(FeesStepNey=_pc(_fu.loc[2017, "pct_change"], 0), FeesStepSau=_pc(_fu.loc[2023, "pct_change"], 0), FeesLogRankSau=ordinal(_fu.loc[2023, "rank_log"]))
_cn = sw.loc[(2, "clustering_x", 2017)]
M.update(ClNeyRank=ordinal(_cn["rank_baseline"]))
# clubs that the money reached (notebook 18)
_ex = t("exposed_clubs").set_index(["event", "date", "outcome"])
_pp = lambda x: sgn(100 * x, 1)
for _k, _e, _d in (("ExNey", "Neymar", 2017), ("ExSa", "Saudi", 2023)):
    r = _ex.loc[(_e, _d, "kept")]
    M.update({_k + "Kept": _pp(r.effect), _k + "KeptCI": f"[{_pp(r.ci_low)}, {_pp(r.ci_high)}]",
              _k + "KeptMean": pct(r.mean_other), _k + "N": f0(r.n_exposed), _k + "All": f0(r.n_clubs)})
_eb = t("exposed_pre_controls").query("outcome == 'kept'").set_index("event")
M.update(PreNeyKept=_pp(_eb.effect["Neymar"]), PreSaKept=_pp(_eb.effect["Saudi"]), PreKeptReached=pct(_eb.mean_exposed["Saudi"]))
_iw = t("exposed_interval_check").query("outcome == 'kept'").set_index("event").ratio
M.update(ExNeyWide=f1(_iw["Neymar"]), ExSaWide=f1(_iw["Saudi"]))
_ld = t("exposed_lead_change").iloc[0]
M.update(ExSaLead=_pp(_ld.change), ExSaLeadCI=f"[{_pp(_ld.ci_low)}, {_pp(_ld.ci_high)}]", ExSaFall=f0(-100 * _ex.loc[("Saudi", 2023, "kept"), "ci_low"]))
_ee = _ex.xs("kept", level="outcome").loc["Saudi"].drop(2023).effect
M.update(ExSets=f0(_ex.loc[("Saudi", 2023, "kept"), "n_placebo"]), ExNeyPl=f0(_ex.loc[("Neymar", 2017, "kept"), "n_placebo"]),
         ExSaKeptEarly=f"{_pp(_ee.min())} to {_pp(_ee.max())}")
_rows = []
for _o, _l in (("kept", "Partners it already had"), ("clustering", "Change in local clustering"),
               ("partners", "Change in number of partners")):
    cells = []
    for _e, _d in (("Neymar", 2017), ("Saudi", 2023)):
        r = _ex.loc[(_e, _d, _o)]
        cells += [f1(100 * r.mean_other).replace("-", "\\textminus{}"), f"{_pp(r.effect)} [{_pp(r.ci_low)}, {_pp(r.ci_high)}]", pct(r.placebo_share_below)]
    _rows.append(" & ".join([_l] + cells) + "\\\\")
(OUT / "tab_exposed.tex").write_text("\n".join(_rows) + "\n\\bottomrule\n")
_pl = lr[lr.league == "Premier League"].set_index("season")
M.update(PlLeafPre=f0(_pl.single_link_clubs[2022]), PlLeafPost=f0(_pl.single_link_clubs[2025]),
         PlPartPre=f0(_pl.partners[2022]), PlPartPost=f0(_pl.partners[2025]),
         **{f"{c}Only{k}": ordinal(x.betweenness_rank_leagues_only[y]) for c, x in (("Pl", _pl), ("Sa", sr))
            for k, y in zip("ABC", (2023, 2024, 2025))})
_es = t("neymar_event_study").set_index(["season", "band"]).loc[(2017, "mid")]
M["EsMidNey"] = f"{sgn(_es.coef)} [{sgn(_es.lo)}, {sgn(_es.hi)}]"
_pt = t("neymar_pretrend").iloc[0]
_lf = t("neymar_did").set_index(["Unnamed: 0", "outcome"]).loc[("near_post", "log fee")]
M.update(PreRise=sgn(_pt.near_rise_per_season), PreRiseP=f2(_pt.near_rise_p), PreShareEarly=pct(_pt.share_before),
         DidLate=sgn(_pt.near_late), DidLateCI=f"[{sgn(_pt.near_late_lo)}, {sgn(_pt.near_late_hi)}]",
         DidFeeNear=sgn(_lf.coef), DidFeeMaxPct=pct(np.exp(_lf.ci_high) - 1), DidFeeNearCI=f"[{sgn(_lf.ci_low)}, {sgn(_lf.ci_high)}]")
_rs = t("saudi_resale_model").set_index(["basis", "model"]).p_null
M.update(ResPMarket=f2(_rs[("purchases", "market average")]), ResPAge=f2(_rs[("purchases", "age")]))
from panel import load_panels, step_pct, step_rank
_ns = load_panels()["no_saudi"]
_ap = load_panels()["baseline"].avg_path_raw      # two seasons before COVID, two during, two after
M.update(CovPathPre=f1(_ap.loc[[2018, 2019]].mean()), CovPathMid=f1(_ap.loc[[2020, 2021]].mean()),
         CovPathPost=f1(_ap.loc[[2022, 2023]].mean()))
_bp3 = load_panels()["baseline"]
M["CovGiantNull"] = pct(step_rank(_bp3.giant_frac_null_mean, 2022)[0] / step_rank(_bp3.giant_frac_raw, 2022)[0])
_nb = [100 * step_rank(_ns.non_big5_buyer_share, d)[0] for d in range(2018, 2022)]
# Who pays the larger share outside the Big-5: each buyer group's part of the step at the Saudi date, in points of all
# fees, and the leagues ranked by all fees paid (the report's rank leaves out fees within a league).
_pd = _all_clean[_all_clean.paid]
_by = _pd.groupby([_pd.season, _pd.dst.map(_lg).fillna("untracked")]).fee.sum().unstack(fill_value=0)
_st = (100 * _by.div(_by.sum(axis=1), axis=0)).pipe(lambda s: s.loc[[2023, 2024]].mean() - s.loc[[2021, 2022]].mean())
_rise = _st.drop(["GB1", "ES1", "L1", "IT1", "FR1"])
M.update(NbRise=f1(_rise.sum()), NbRiseSa=f1(_rise["SA1"]), NbRiseSaShare=pct(_rise["SA1"] / _rise.sum()),
         NbNoSaNext=sgn(100 * step_rank(_ns.non_big5_buyer_share, 2024)[0], 1), NbNoSaAny=sgn(max(100 * step_rank(_ns.non_big5_buyer_share, d)[0] for d in range(2016, 2023)), 1),
         SauAllFeesRank=ordinal(_by.drop(columns="untracked").loc[2023].rank(ascending=False)["SA1"]))
M.update(NbNoSaMin=sgn(min(_nb), 1), NbNoSaMax=sgn(max(_nb), 1), ClNoSaRank=ordinal(step_rank(_ns.clustering_x, 2023)[1]))
pcs = t("positive_control_smallest").set_index(["event", "shock"])
pch = t("positive_control_hub").set_index(["f", "season"])
pcl = t("positive_control_limit")
_pcd = t("positive_control")
_hubs = _pcd[_pcd["shock"] == "hub"]
_det = _pcd[_pcd.target].set_index(["event", "shock", "f"])         # detections of the targeted measure
_sau = _det.loc[[("Ronaldo", k, f) for k, f in pcs.loc["Ronaldo"].f_flagged.items()]]
_weak = _sau.loc[_sau.detected.idxmin()]                              # the shakiest of the four Saudi thresholds
_hub_hits = round(pch.loc[(pch.index.get_level_values("f").max(), 2023), "new_metric_flagged"] * _hubs.draws.max())
from scipy.stats import beta as _beta
_low = _det.loc[[(e, k, f) for (e, k), f in pcs.f_flagged.items() if f > 0]].pipe(lambda d: d.loc[d.detected.idxmin()])
M.update(PcLowHits=f0(_low.detected), PcLowLo=pct(_low.rate_lo).replace("\\%", ""), PcLowHi=pct(_low.rate_hi))
M.update(PcSauHits=f0(_weak.detected), PcHubHits=f0(_hub_hits),
         PcHubLo=pct(_beta.ppf(0.025, _hub_hits, _hubs.draws.max() - _hub_hits + 1)).replace("\\%", ""),
         PcHubHi=pct(_beta.ppf(0.975, _hub_hits + 1, _hubs.draws.max() - _hub_hits)))
_pf = lambda ev, k: f"{100 * pcs.loc[(ev, k), 'f_flagged']:g}\\%"
M.update(PcRecipSau=_pf("Ronaldo", "reciprocity"), PcEliteNey=_pf("Neymar", "rich_club20"), PcEliteSau=_pf("Ronaldo", "rich_club20"),
         PcTriNey=_pf("Neymar", "clustering"), PcTriSau=_pf("Ronaldo", "clustering"), PcBlocSau=_pf("Ronaldo", "modularity"),
         PcMinNey=f"{100 * pcs.loc['Neymar'].f_flagged.replace(0, np.nan).min():g}", PcMaxNey=f"{100 * pcs.loc['Neymar'].f_flagged.max():g}\\%",
         PcMinSau=f"{100 * pcs.loc['Ronaldo'].f_flagged.min():g}", PcMaxSau=f"{100 * pcs.loc['Ronaldo'].f_flagged.max():g}\\%",
         PcSauLinkPct=pct(pch.saudi_links_2023.iloc[0] / pch.links_2023.iloc[0], 1),
         PcHubRank=ordinal(pch.loc[(2, 2023), "betweenness_rank"]), PcHubRankFour=ordinal(pch.loc[(2, 2024), "betweenness_rank"]), PcHubRankFive=ordinal(pch.loc[(2, 2025), "betweenness_rank"]), PcHubObs=ordinal(pch.loc[(0, 2023), "betweenness_rank"]),
         PcHubMax=_num[int(pch.index.get_level_values("f").max())], PcHubMaxFlag=pct(pch.loc[(pch.index.get_level_values("f").max(), 2023), "new_metric_flagged"]),
         PcFloor=f"1/{round(1 / pcl.p_floor.iloc[0])}", PcOrders=f"{round(1 / pcl.p_floor.iloc[0])}", PcHubSeeds=f0(_hubs.draws.max()),
         PcSeeds=f0(re.search(r"N_SEEDS = (\d+)", (ROOT / "notebooks" / "15_positive_control.py").read_text())[1]),
         PanelNull="1{,}000",
         PanelNullMv=re.search(r"N_NULL_MOVEMENT = \d+, (\d+)", (ROOT / "src" / "panel.py").read_text())[1])
# the unit and the cut-offs of the robustness rule (notebooks 04 and 05), and undisclosed fees (notebook 08)
_us = t("unit_sensitivity").set_index(["metric", "unit", "event"])
M.update(UnClustRankZ=ordinal(_us.loc[("clustering_x", "grows with the market", "Ronaldo"), "rank_baseline"]),
         UnClustRank=ordinal(_us.loc[("clustering_x", "fair", "Ronaldo"), "rank_baseline"]),
         UnFeesRank=ordinal(_us.loc[("log_fees", "fair", "Ronaldo"), "rank_baseline"]),
         UnFeesRankBal=ordinal(_us.loc[("log_fees", "fair", "Ronaldo"), "rank_balanced"]),
         UnFeesRankEur=ordinal(_us.loc[("log_fees", "grows with the market", "Ronaldo"), "rank_baseline"]))
_uf = t("undisclosed_fees").iloc[0]
M.update(UdAll=pct(_uf.blank_all), UdWorth=pct(_uf.blank_worth_1m), UdFirst=pct(_uf.blank_first), UdLast=pct(_uf.blank_last),
         UdWorst=f0(_uf.resales_worst_case), UdPurBlank=_num[int(_uf.purchases_blank)], UdWorstP=f2(_uf.worst_p),
         UdOutBlank=f0(_uf.saudi_out_blank), DepPlayers=f0(_uf.saudi_out_players), DepHidden=f0(_uf.dep_hidden_sales))
# clustering, all clubs, against the random networks (Figure 4b)
_tw = _mp.loc["baseline"]
_twm = lambda c, a, b: pct(_tw.loc[[a, b], c].mean(), 1)
_tr = t("triangles").set_index("season")
M.update(ClPre=_twm("clustering_raw", 2015, 2016), ClPost=_twm("clustering_raw", 2017, 2018),
         ClDegMin=f1((_tw.clustering_raw / _tw.clustering_null_mean).min()), ClDegMax=f1((_tw.clustering_raw / _tw.clustering_null_mean).max()),
         ClNull=_twm("clustering_null_mean", 2017, 2018), ClTwenty=pct(_tw.loc[2020, "clustering_raw"], 1),
         TriPre=f0(_tr.clubs_in_triangle[2016]), TriPost=f0(_tr.clubs_in_triangle[2017]),
         NbPre=pct(_tw.loc[[2021, 2022], "non_big5_buyer_share"].mean()), NbPost=pct(_tw.loc[[2023, 2024], "non_big5_buyer_share"].mean()),
         NbLast=pct(_tw.loc[2025, "non_big5_buyer_share"]))
_fg = t("club_network_figure").set_index("window")
M.update(FigSaLinksPre=_num[int(_fg.saudi_links["before"])], FigSaLinksPost=f0(_fg.saudi_links["after"]), FigClubs=f0(_fg.clubs["after"]))
# distinct partner clubs of the Saudi league (src/saudi_partners.py), its money against its structure, and the movement layer
_sp1 = t("partner_clubs").query("league == 'SA1'").set_index(["layer", "date"])
_sp2 = t("partner_clubs_saudi").set_index(["layer", "first_season"])
M.update(SpPaidPre=f0(_sp1.before[("paid", 2023)]), SpPaidPost=f0(_sp1.after[("paid", 2023)]),
         SpMovePre=f0(_sp1.before[("movement", 2023)]), SpMovePost=f0(_sp1.after[("movement", 2023)]),
         SpPaidNeyPre=f0(_sp1.before[("paid", 2017)]), SpPaidNeyPost=f0(_sp1.after[("paid", 2017)]),
         SpPaidPeak=f0(_sp2.loc["paid"].partners.loc[:2021].max()), SpPaidMore=f0(_sp1.rank_after[("paid", 2023)] - 1),
         SpActPre=f0(_sp2.saudi_clubs_active[("paid", 2021)]), SpActPost=f0(_sp2.saudi_clubs_active[("paid", 2023)]))
for _k, _c in (("Fix", "partners_fixed_panel"), ("Rel", "partners_with_relegated")):
    M.update({f"Sp{_k}Pre": f0(_sp2.loc[("paid", 2021), _c]), f"Sp{_k}Post": f0(_sp2.loc[("paid", 2023), _c]),
              f"Sp{_k}MovePre": f0(_sp2.loc[("movement", 2021), _c]), f"Sp{_k}MovePost": f0(_sp2.loc[("movement", 2023), _c])})
_cs = t("calibrated_steps").query("event == 'Ronaldo'").set_index("metric")
_nm = t("shock_step_tests").query("event == 'Ronaldo'").set_index("metric")["pct_change"]
M.update(SpModP=f2(_cs.p["modularity_x"]), SpBothBH=f2(_cs.q["modularity_x"]),
         SpNbPct=_pc(_nm["non_big5_buyer_share"], 1), SpModPct=_pc(_nm["modularity_x"], 1))
_mvs = t("movement_steps").set_index(["date", "metric"])
M.update(MvNeyBest=ordinal(_mvs.loc[2017].rank_baseline.min()), MvPathPct=_pc(_mvs.loc[(2023, "avg_path_x"), "pct_change"], 1),
         MvPathFixed=ordinal(_mvs.loc[(2023, "avg_path_x"), "rank_balanced"]), MvClPct=_pc(_mvs.loc[(2023, "clustering_x"), "pct_change"], 0),
         MvRcPct=_pc(_mvs.loc[(2023, "rich_club20_x"), "pct_change"], 0), MvClAll=ordinal(_mvs.loc[(2023, "clustering_x"), "rank_baseline"]),
         MvRcAll=ordinal(_mvs.loc[(2023, "rich_club20_x"), "rank_baseline"]))
# planted shocks: smallest noticed size per event (Table in the robustness appendix)
_plant = []
for _k, _l in (("reciprocity", "Two-way trading"), ("clustering", "Closed triangles"), ("rich_club20", "Denser top-20 elite"),
               ("modularity", "Tighter communities")):
    _c = [_l]
    for _e in ("Neymar", "Ronaldo"):
        r = pcs.loc[(_e, _k)]
        _c += ["never" if pd.isna(r.f_flagged) else ("already robust" if r.f_flagged == 0 else f"{100 * r.f_flagged:g}\\% ({_det.loc[(_e, _k, r.f_flagged)].detected}/{_det.loc[(_e, _k, r.f_flagged)].draws})"),
               f"{100 * r.largest_feasible_f:g}\\%"]
    _plant.append(" & ".join(_c) + " \\\\")
(OUT / "tab_planted.tex").write_text("\n".join(_plant) + "\n\\bottomrule\n")
_cas = t("cascade_sensitivity", index_col=0).loc["no minimum packet"]
M.update(CasNoMinClubs=f0(_cas.clubs_reached), CasNoMinPct=pctile(_cas.percentile_reach),
         StudyRows=f0(cov["all moves"].sum()), StudyPaid=f0(cov["paid moves"].sum()))
_fees = t("shock_metric_panel", index_col=0).loc[[2017, 2018]]
_pm = t("shock_metric_panel", index_col=0).median_log_premium
M["PremMedBoth"] = pct(np.exp(_pm[2017]) - 1)   # median fee above market value, equal in 2016/17 and 2017/18 (checked)
M["AllBigShare"] = pct((_fees.big5_seller_share * _fees.total_fees_bn).sum() / _fees.total_fees_bn.sum())

# --- plain-language article (publication/article.tex) -------------------------------------
_fc = t("fact_check")
M["NeyFee"] = f0(_fc[_fc["item"].str.startswith("Neymar, Barcelona")].dataset_eur_m.iloc[0])

# --- write macros --------------------------------------------------------------------------
OUT.mkdir(exist_ok=True)
# --- Calibrated permutation test (notebook 14) -------------------------------------------------------
from steptest import weights
cs = t("calibrated_steps")
cj = t("calibrated_joint").set_index("date")
_rob = sg[sg.significant]
_ev = {"Neymar": 2017, "Ronaldo": 2023}
_jev = cj.loc[list(_ev.values()), ["money", "topology"]]
M.update(CalNTests=f0(len(cs)), CalMinQ=f2(cs.q.min()), CalNSigQ=_num[int((cs.q < 0.10).sum())],
         CalRobPMin=f2(_rob.p.min()), CalRobPMax=f2(_rob.p.max()),
         CalMinP=f2(cs.p.min()), CalJointMin=f2(_jev.min().min()), CalJointMax=f2(_jev.max().max()),
         CalTopDateP=f2(cj.loc[2000 + int(top[:2]), "topology"]),
         CalMaxQ=f2(cs.q.max()), CalAssignA=f0(len(weights(12, "changes"))), CalAssignB=f0(len(weights(12, "levels"))))
assert (cs.holm == 1).all()      # the report gives one number for all of them
M["NMetrics"] = f0(sw.reset_index().metric.nunique())  # metrics in the window-width check (notebook 11)
M.update(CalJointNeyTopo=f2(cj.loc[2017, "topology"]), CalJointSauTopo=f2(cj.loc[2023, "topology"]),
         CalJointNeyMoney=f2(cj.loc[2017, "money"]), CalJointSauMoney=f2(cj.loc[2023, "money"]))
# ordinal forms of ranks quoted in running text ("ranks only 7th of nine")
for _k in ("TrMonSauZRank", "AtSauZRank", "AtNeyZRank", "OwNewRankPre", "OwNewRankPost"):
    M[_k + "Ord"] = ordinal(M[_k])
print(f"wrote {len(M)} macros and 4 tables to {OUT}")

# --- players the main dataset leaves out, and the longer history (src/history.py) ----------------------
_hs = t("history_steps").set_index(["run", "event", "metric"]).sort_index()
_hh = t("history_headlines").set_index("run")
_hg = t("history_gap").astype({"season": str}).set_index(["version", "season"])
_hl = t("history_leagues").set_index(["league", "season"]).sort_index()
_ho = t("history_overlap").iloc[0]
_fs = t("neymar_first_step")
_cf = pd.read_csv(ROOT / "data" / "processed" / "transfers_clean.csv.gz", usecols=["date", "fee"])
_ru, _sa = _hl.loc["RU1"], _hl.loc["SA1"]
from networks import balanced_panel, load_clean
_bd, _bc = load_clean()
_bal_ids = balanced_panel(_bd)
_pas = t("sensitivity_step_width").query("k == 2")
_att_ney = t("attack_steps").query("metric == 'R_x' and variant == 'baseline' and event == 'Neymar'").iloc[0]
_att_steps = t("attack_steps").query("metric == 'R_x' and variant == 'baseline' and event == 'Ronaldo'").iloc[0]
_lvc = t("saudi_communities").set_index("window").lv_saudi_in_main_module
_sws = t("small_world").path_ratio
M.update(GapOld=f0(_hg.loc[("before", "old"), "players"]),
         BalClubs=f0(len(_bal_ids)), BalSaudi=_num[len(_bal_ids & set(_bc[_bc.group == "Saudi"].club_id))],
         LvSauPre=pct(_lvc.ronaldo_pre), LvSauPost=pct(_lvc.ronaldo_post), SwPathMin=f2(_sws.min()), SwPathMax=f2(_sws.max()),
         RuleMoves=_num[round((_pas.rank_baseline <= 2).sum() / 9)], RulePass=_num[round(_pas.passes.sum() / 9)],
         AtSauZTr=ordinal(_att_steps.rank_tracked), AtSauZBal=ordinal(_att_steps.rank_balanced),
         AtSauXRank=ordinal(_att_steps["rank"]), AtNeyXRank=ordinal(_att_ney["rank"]))
M.update(GapAll=f0(_hg.loc[("before", "all"), "missing"]), GapPlayers=f0(_hg.loc[("before", "all"), "players"]),
         GapFilled=f0(_hg.loc[("before", "all"), "missing"] - _hg.loc[("main", "all"), "missing"]),
         GapBig=f0(_hg.loc[("before", "peak20m"), "missing"]), GapBigFilled=f0(_hg.loc[("before", "peak20m"), "missing"] - _hg.loc[("main", "peak20m"), "missing"]),
         GapBeforeSeventeen=pct(_hg.loc[("before", "2017"), "share"]), GapSeventeen=pct(_hg.loc[("main", "2017"), "share"], 1),
         GapBeforeTwoThree=pct(_hg.loc[("before", "2023"), "share"]), GapFirst=pct(_hg.loc[("main", "2014"), "share"]),
         HiTwBefore=_pc(_hs.loc[("before", "Neymar", "reciprocity_x"), "pct"], 0), HiTwMain=_pc(_hs.loc[("main", "Neymar", "reciprocity_x"), "pct"], 0),
         HiNbLongBal=ordinal(_hs.loc[("main_long", "Saudi", "non_big5_buyer_share"), "rank_balanced"]), HiDates=f0(_hs.loc["long"].dates.iloc[0]), HiTop=f0(_hs.loc["long"].top.iloc[0]),
         RuShare=pct(_ru.share.max(), 1), RuSeason=f"20{lab(int(_ru.share.idxmax()))}", RuRank=ordinal(_ru.loc[_ru.share.idxmax(), "rank"]),
         RuShareAfter=pct(_ru.share.loc[2015], 1), RuBoomMin=pct(_ru.share.loc[2010:2013].min()), RuBoomMax=pct(_ru.share.loc[2010:2013].max()),
         RuSinkPeak=f2(_ru.sink[_ru.share.idxmax()]), OverFound=pct(_ho.found, 1), OverSame=pct(_ho.same_fee), OverN=f0(_ho.paid_moves),
         GapStill=f0(_hg.loc[("main", "all"), "missing"]), GapGrowthBefore=f1(_hh.paid_last["before"] / _hh.paid_first["before"]), RuSinkMin=f2(_ru.sink.loc[2010:2012].min()), RuSinkMax=f2(_ru.sink.loc[2010:2012].max()),
         SaSharePeak=pct(_sa.share.max(), 1), SaShareLast=pct(_sa.share.loc[2025], 1),
         CalModP=f2(cs.set_index(["event", "metric"]).p[("Ronaldo", "modularity_x")]),
         CalModQ=f2(cs.set_index(["event", "metric"]).q[("Ronaldo", "modularity_x")]),
         FixSaModRank=ordinal(step_rank(load_panels()["balanced_saudi"].modularity_x, 2023)[1]),
         FeeFebMay=pct(_cf[_cf.date.str[5:7].isin(["02", "03", "04", "05"])].fee.sum() / _cf.fee.sum()),
         CasSpend=f0(_fs.fee_m.sum()), CasDemFee=f0(_fs.set_index("player").fee_m["Ousmane Dembélé"]),
         CasDemGot=f0(_fs.set_index("player").amount_m["Ousmane Dembélé"]), DidPremNearPct=_pc(np.exp(_real.near_post) - 1, 0))
_bl = t("break_by_league").set_index("dropped").share_kept
_bt3 = t("step_top_date_attribution").set_index("metric").loc["assortativity_x"]
_bt3 = _bt3["Saudi clubs removed"] / _bt3["all clubs"]
_hcl = t("history_steps").query("event == 'Neymar' and metric == 'clustering_x'").set_index("run")
M["HiClEvery"] = sgn(100 * _hcl.pct["everyone"], 0) + "\\%"
M.update(BrkBigFive=pct(_bl["Big-5"]), BrkOneMin=pct(_bl.drop(["Big-5", "none"]).min()),
         BrkNoSa=pct(_bt3))
_runs = ["before", "main", "everyone", "main_long", "long"]
# Clustering by two measures, on the full networks and with every season cut to the same number of links
# (src/equal_links.py), and how often the rule passes for random orders of the seasons (src/rule_rate.py).
_eq = t("equal_links").set_index(["metric", "date"])
_eqs = t("equal_links_seasons").groupby("network").links.first()
_rr = t("rule_rate").set_index("null").drop("observed").any_at_a_date
_re = t("rule_rate").set_index("null").drop("observed").any_at_an_event.astype(float)
_sp = t("saudi_prices").set_index(["period", "purchases_by"]).loc["2023/24-2025/26"]
_sq = t("saudi_prices").set_index(["period", "purchases_by"]).loc["2021/22-2022/23"]
_more = lambda r: (pct(r.median_ratio - 1), f"{pct(r.lo - 1)}--{pct(r.hi - 1)}" if r.lo >= 1 else f"{sgn(100 * (r.lo - 1), 0)}\\% to {sgn(100 * (r.hi - 1), 0)}\\%")
_sim, _pre = (x.loc["Saudi clubs against others, similar players"] for x in (_sp, _sq))
M.update(RuleEvent=f"{100 * _re.min():.0f}--{100 * _re.max():.0f}\\%",
         PriceSa=f2(_sp.loc["Saudi clubs, from other leagues"].median_ratio),
         PriceSaCI=f"{_sp.loc['Saudi clubs, from other leagues'].lo:.2f}--{_sp.loc['Saudi clubs, from other leagues'].hi:.2f}",
         PriceSaN=f0(_sp.loc["Saudi clubs, from other leagues"].purchases),
         PriceOth=f2(_sp.loc["Other clubs, from other leagues"].median_ratio),
         PriceDom=f1(_sp.loc["Saudi clubs, from Saudi clubs"].median_ratio),
         PriceSim=_more(_sim)[0], PriceSimCI=_more(_sim)[1], PriceSimPre=_more(_pre)[0], PriceSimPreCI=_more(_pre)[1])
M.update(RuleOrders=f"{int(re.search(r'N_PERM = (\d+)', (ROOT / 'src' / 'rule_rate.py').read_text())[1]):,}",
         RuleRand=f"{100 * _rr.min():.0f}--{pct(_rr.max())}", EqLinks=f0(_eqs["baseline"]), EqLinksTracked=f0(_eqs["tracked"]), EqLinksFixed=f0(_eqs["balanced"]),
         EqDraws=re.search(r"N_DRAWS, N_NULL = (\d+)", (ROOT / "src" / "equal_links.py").read_text())[1])
M.update(EqAsTracked=ordinal(_eq.loc[("assortativity_x", 2022), "rank_tracked"]), EqAsFixed=ordinal(_eq.loc[("assortativity_x", 2022), "rank_balanced"]))
# The undirected null, clustering by degree class (src/undirected_null.py), whether communities persist (src/communities.py),
# where the search for the assortativity bounds starts, and undisclosed fees filled in (src/missing_fees.py).
_un = t("undirected_null").query("layer == 'paid' and network == 'baseline'")
_ug = 100 * (_un.links_directed_null / _un.partner_links - 1)
_us3 = t("undirected_null_steps").query("layer == 'paid' and date in (2017, 2023)").pivot(index=["metric", "date"], columns="null", values="pct")
_cd = 100 * t("clustering_by_degree").set_index(["date", "metric"])
_cp = t("community_persistence").set_index("date")
_ab = t("assort_bounds_check").query("layer == 'paid'")
_ab_move = np.r_[_ab.position_best - _ab.position, _ab.position_rand_best - _ab.position_rand]
_mf = t("missing_fees").set_index(["scenario", "metric", "date"])
_ms = t("missing_fees_saudi").set_index(["scenario", "season"])
_fs = t("missing_fees_shares").set_index("players").loc["all"]
_nb3 = lambda s: _mf.loc[(s, "non_big5_buyer_share", 2023)]
M.update(UnLinksMin=f1(_ug.min()), UnLinksMax=f1(_ug.max()) + "\\%", UnGap=f1(100 * (_us3.directed - _us3.undirected).abs().max()),
         CdLow=f0(_cd.loc[(2017, "clustering"), "low"]), CdTotal=f0(_cd.loc[(2017, "clustering"), "total"]),
         CdHubNey=f0(-_cd.loc[(2017, "transitivity"), "high"]), CdHubSau=f1(_cd.loc[(2023, "transitivity"), "high"]),
         CdTransSau=f1(_cd.loc[(2023, "transitivity"), "total"]),
         CmPre=pct(_cp.saudi_before[2023]), CmPost=pct(_cp.saudi_after[2023]), CmCompany=pct(_cp.company[2023]), CmCompanyMin=pct(_cp.company.min()), CmCompanyMax=pct(_cp.company.max()),
         CmAri=f2(_cp.ari[2023]), CmAriMin=f2(_cp.ari.min()), CmAriMax=f2(_cp.ari.max()), CmAriSeeds=f2(_cp.ari_seeds[2023]),
         AbStarts=_num[int(_ab.starts.max())], AbMove=f"{np.ceil(1000 * np.abs(_ab_move).max()) / 1000:g}",
         MfSame=_pc(_nb3("same odds").pct, 0), MfAll=_pc(_nb3("all paid").pct, 0),
         MfAllMed=_pc(_nb3("all paid, median").pct, 0), FeePaid=pct(_fs.paid), FeeFree=pct(_fs.free), FeeUnknown=pct(_fs.unknown),
         MfSinkMin=f2(min(_ms.loc[(s, 2023), "sink"] for s in ("same odds", "all paid", "all paid, median"))),
         MfDraws=re.search(r"N_DRAWS, N_NEAR = (\d+)", (ROOT / "src" / "missing_fees.py").read_text())[1])
_P3 = [load_panels()[n] for n in ("baseline", "tracked", "balanced")]


def _clust_cell(metric, date, equal):
    if equal:
        r = _eq.loc[(metric, date)]
        size, ranks = r.pct, [int(r[f"rank_{n}"]) for n in ("baseline", "tracked", "balanced")]
    else:
        size, ranks = step_pct(_P3[0], metric, date), [step_rank(p[metric], date)[1] for p in _P3]
    cell = f"{_pc(size, 0)} & {'/'.join(map(str, ranks))}"
    return " & ".join(f"\\textbf{{{c}}}" for c in cell.split(" & ")) if abs(size) >= 0.05 and max(ranks) <= 2 else cell


(OUT / "tab_clustering.tex").write_text("\n".join(
    f"{name}, {'equal links' if equal else 'all links'} & {_clust_cell(m, 2017, equal)} & {_clust_cell(m, 2023, equal)} \\\\"
    for m, name in (("clustering_x", "Mean local clustering (our measure)"), ("transitivity_x", "Transitivity"))
    for equal in (False, True)) + "\n\\bottomrule\n")


def _step_cell(run, event, metric):
    r = _hs.loc[(run, event, metric)]
    ranks = "/".join(f"{int(r[f'rank_{n}'])}" for n in ("baseline", "tracked", "balanced"))
    cell = f"{_pc(r.pct, 0)}\\enspace {ranks}"
    return f"\\textbf{{{cell}}}" if r.robust else cell


rows = [["Dates compared", *[f0(_hs.loc[k].dates.iloc[0]) for k in _runs]],
        ["Paid moves, 2017/18", *[f0(_hh.paid_2017[k]) for k in _runs]],
        ["Two-way trading, Neymar", *[_step_cell(k, "Neymar", "reciprocity_x") for k in _runs]],
        ["Clustering, Neymar", *[_step_cell(k, "Neymar", "clustering_x") for k in _runs]],
        ["Outside Big-5, Saudi", *[_step_cell(k, "Saudi", "non_big5_buyer_share") for k in _runs]],
        ["Modularity, Saudi", *[_step_cell(k, "Saudi", "modularity_x") for k in _runs]],
        ["Saudi spending rank", *[f0(_hh.saudi_rank[k]) for k in _runs]],
        ["Saudi sink index", *[f2(_hh.saudi_sink[k]) for k in _runs]],
        ["Repeat partners, Saudi", *[sgn(100 * _hh.kept[k], 1) for k in _runs]]]
(OUT / "tab_history.tex").write_text("\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n")

# --- checks of the final pass: unfinished loans, leagues-only betweenness, resale model (src/unfinished_loans.py, notebook 08) ---
from steptest import smallest_p
_lo = t("unfinished_loans"); _ll = _lo[_lo.season == 2025]
_bo = t("betweenness_leagues_only").set_index(["version", "season"])
_rc = t("resale_checks").iloc[0]
M.update(LoHidden=f0(round(_ll.hidden.sum(), -1)), LoHiddenPct=pct(_ll.hidden.sum() / _ll.moves_kept.iloc[0]),
         LoMovesLast=f0(_ll.moves_kept.iloc[0]), LoFeeMax=f0(_lo.groupby("season").with_fee.sum().max()),
         LoOnlyKept=ordinal(_bo.loc[("kept", 2023), "leagues_only_rank"]), LoOnlyEqual=ordinal(_bo.loc[("equal", 2023), "leagues_only_rank"]),
         BtOnlyCI=f"{ordinal(_bo.loc[('baseline', 2023), 'leagues_only_lo'])}--{ordinal(_bo.loc[('baseline', 2023), 'leagues_only_hi'])}",
         PowFloor=f0(1 / smallest_p(12)),
         RcPredict=f"{f0(_rc.predict_lo)}--{f0(_rc.predict_hi)}", RcNoValue=f0(_rc.market_no_value), RcPExact=f3(_rc.p_exact),
         RcPRefit=f3(_rc.p_with_refits), RcShort=f0(_rc.market_short), RcExpFull=f1(_rc.expected_full_followup))

lines = ["% Auto-generated by src/report_numbers.py from tables/*.csv - do not edit by hand."]
for k, v in M.items():
    assert k.isalpha(), k
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")

# --- tables --------------------------------------------------------------------------------
def tex_escape(s):
    return (str(s).replace("&", "\\&").replace("%", "\\%").replace("€", "\\euro{}").replace("£", "\\pounds{}")
            .replace("→", "$\\rightarrow$").replace("≈", "$\\approx$").replace("✓", "\\checkmark")
            .replace("✗", "$\\times$").replace("≥", "$\\geq$").replace("_", "\\_"))

fc = t("fact_check")
rows = []
for _, r in fc.iterrows():
    ds = ("blank" if "→" in r["item"] else "--") if pd.isna(r.dataset_eur_m) else f"\\euro{{}}{r.dataset_eur_m:g}m"
    rows.append(f"{tex_escape(r['item'])} & {ds} & {tex_escape(r.independent_report)} & {tex_escape(r.verdict)} \\\\")
(OUT / "tab_fact_check.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

bcases = t("blockbuster_cases")
_order = [("Neymar", 2017), ("Cristiano Ronaldo", 2018), ("Lionel Messi", 2021), ("Cristiano Ronaldo", 2021), ("Kylian Mbappé", 2024)]
_pass_name = {"reciprocity_x": "reciprocity", "big5_seller_share": "Big-5 sellers",
              "non_big5_buyer_share": "non-Big-5 buyers"}
rows = []
for pl, se in _order:
    r = bcases[(bcases.player == pl) & (bcases.season == se)].iloc[0]
    short = {"Cristiano Ronaldo": "Ronaldo", "Lionel Messi": "Messi", "Kylian Mbappé": "Mbapp\\'e"}.get(pl, pl)
    fee = "free" if r.fee_m == 0 else f"{r.fee_m:g}"
    reach = "--" if pd.isna(r.clubs_reached) else (f0(r.clubs_reached) + ("" if pd.isna(r.reach_pctile) else f" ({pctile(r.reach_pctile)})"))
    near = f"{sgn(r.did_near)} [{sgn(r.did_near_lo)}, {sgn(r.did_near_hi)}]".replace("+", "")
    rows.append(f"{short} $\\rightarrow$ {tex_escape(r.buyer).replace('Real Madrid', 'R.~Madrid')} ({lab(int(se))}) & {fee} & {ordinal(r.attention_rank)} & {reach} & "
                f"{near} & {f2(r.did_placebo_p)} \\\\")
(OUT / "tab_blockbusters.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

def minus(s):
    """Typographic minus for negative numbers in text cells ("-0.007 (8)" -> "\\textminus{}0.007 (8)")."""
    return re.sub(r"(?<!\w)-(?=\d)", lambda m: "\\textminus{}", s)

# Robustness table, transposed: one row per headline result, one column per variant
# (column order must match the header in main.tex).
fmt = [("Neymar cascade: clubs reached", "Neymar cascade: clubs reached", lambda v: f"{float(v):.0f}"),
       ("Neymar cascade: multiplier", "Neymar cascade: multiplier", lambda v: f"{float(v):.2f}"),
       ("Neymar: Gini step (rank)", "Neymar: Gini step (rank/9)", lambda v: minus(tex_escape(v))),
       ("Saudi sink index, 23/24", "Saudi sink index 23/24", lambda v: f"{float(v):.3f}"),
       ("Saudi spending rank, 23/24", "Saudi spending rank 23/24", lambda v: f"{float(v):.0f}"),
       ("Saudi: non-Big-5 share step, points (rank)", "Ronaldo: non-Big-5 share step (rank/9)",
        lambda v: minus(re.sub(r"^([+-]?\d*\.\d+)", lambda m: f"{100 * float(m.group(1)):+.1f}", str(v)))),
       ("Saudi: modularity step (rank)", "Ronaldo: modularity step (rank/9)", lambda v: minus(tex_escape(v)))]
rows = [" & ".join([label] + ["---" if pd.isna(rb.loc[var, col]) else f(rb.loc[var, col]) for var in rb.index]) + " \\\\" for label, col, f in fmt]
(OUT / "tab_robustness.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

sel = bp[bp.season.isin([2016, 2017, 2022, 2023, 2025])].sort_values(["layer", "season"], ascending=[False, True])
EVENT_ROW = {2017: "Neymar", 2023: "Saudi"}
rows = []
for layer, title in [("paid", "Paid layer (transfers with a fee)"), ("movement", "Movement layer (all permanent moves)")]:
    # The first group heading is written in main.tex: a \multicolumn cannot start an \input file in a tabular.
    if rows:
        rows.append("\\addlinespace[3pt]")
        rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
    for _, r in sel[sel.layer == layer].iterrows():
        cells = [lab(int(r.season)), f"{r.N:,.0f}", f"{r.L:,.0f}", f"{r.mean_degree:.1f}",
                 f"{100 * r.giant_frac:.0f}\\%", f"{r.avg_path:.1f}",
                 f"{r.clustering:.3f} ({r.clustering_z:+.1f})",
                 f"{r.assortativity:.2f} ({r.assortativity_z:+.1f})",
                 f"{r.reciprocity:.3f} ({r.reciprocity_z:+.1f})"]
        if int(r.season) in EVENT_ROW:
            cells[0] = f"\\textbf{{{cells[0]}}}"
            cells[0] += f" \\scriptsize({EVENT_ROW[int(r.season)]})"
        rows.append(" & ".join(cells) + " \\\\")
(OUT / "tab_basic.tex").write_text("\n".join(rows).replace(",", "{,}") + "\n\\bottomrule\n")
# All 26 event tests: size, p and Benjamini-Hochberg value (Holm's are all 1)
_all = t("calibrated_steps").merge(t("shock_step_tests")[["event", "metric", "pct_change"]], on=["event", "metric"]).set_index(["event", "metric"])
_names = {**SIG_LABEL, "median_log_premium": "Median premium", "big5_seller_share": "Share received by the Big-5",
          "reciprocity_x": "Two-way trading", "assortativity_x": "Assortativity", "rich_club20_x": "Rich club", "avg_path_x": "Path length"}
_cell = lambda e, m: f"{100 * _all["pct_change"][(e, m)]:+.1f}\\%".replace("-", "\\textminus{}") + f" & {_all.p[(e, m)]:.2f} & {_all.q[(e, m)]:.2f}"
(OUT / "tab_tests.tex").write_text("\n".join(f"{_names[m]} & {_cell('Neymar', m)} & {_cell('Ronaldo', m)} \\\\"
                                             for m in _all.loc["Neymar"].index) + "\n\\bottomrule\n")
SIG_ORDER = {"Neymar": 0, "Ronaldo": 1}
rows = []
for _, r in sg.sort_values(["event", "kind", "pct_change"], key=lambda c: c.map(SIG_ORDER) if c.name == "event" else c).iterrows():
    ev = "Neymar" if r.event == "Neymar" else "Saudi"
    rk = [int(r.rank_baseline), int(r.rank_tracked), int(r.rank_balanced),
          step_rank(load_panels()["balanced_saudi"][r.metric], _ev[r.event])[1]]
    cells = [ev, SIG_LABEL[r.metric], f"{100 * r['pct_change']:+.1f}\\%".replace("-", "\\textminus{}"),
             *[f"\\textbf{{{k}}}" if k <= 2 else str(k) for k in rk],
             f"{r.p:.2f}", "\\textbf{Yes}" if r.significant else "No"]
    rows.append(" & ".join(cells) + " \\\\")
(OUT / "tab_significance.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

