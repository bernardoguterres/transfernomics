# %% [markdown]
# # 08 · Why is Saudi Arabia a sink? A resale model with the market as the null
# Saudi clubs buy players for fees but rarely sell them on for a fee (notebook 03). Is that because of
# **which players they buy** (older players, who rarely fetch a fee anywhere), or because Saudi clubs
# **behave differently** from other buyers of similar players?
#
# The null model reassigns the market's resale behaviour to the Saudi purchases: fit the probability
# that a purchase is resold for a fee on every other club's purchases, predict it for each Saudi
# purchase, and compare the expected number of resales with the observed one.
#
# 1. **Purchases.** Covariates: age at purchase (and its square), log fee, log market value (with an
#    indicator for a missing value), position, the buyer's league tier (Big-5, other tracked, untracked;
#    Saudi clubs get the tier of other tracked leagues), whether the move crossed leagues, and season.
#    A purchase for a fee is *resold* if the player's next move is out of the buying
#    club, for a fee, within 730 days. Only purchases whose 730-day window ends before the data
#    snapshot are used, so the Saudi cohort is 2023/24 (players bought from clubs outside the league).
# 2. **Departures** (check). Every permanent move out of a tracked league in 2023/24–2025/26 (the
#    Saudi departures of notebook 03): does it carry a fee?
#
# Intervals: 1,000 bootstrap replicates resampling the fitting sample and the Saudi cohort, refitting
# each time. The "market-behaviour" null: each sale is independent with its predicted probability, so the count has an
# exact (Poisson-binomial) distribution, giving the chance of observing as few resales as were observed.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import style; style.apply()
from networks import load_clean
from clean import SNAPSHOT, load_raw

df, clubs = load_clean()
league = clubs.set_index("club_id").league.to_dict()
SAUDI = set(clubs[clubs.league == "SA1"].club_id)
players = load_raw()["players"][["player_id", "date_of_birth", "position"]]
df = df.merge(players, on="player_id", how="left")
df["age"] = (df.date - pd.to_datetime(df.date_of_birth, errors="coerce")).dt.days / 365.25
df["position"] = df.position.fillna("Missing")
df["src_lg"] = df.src.map(league).fillna("untracked")
df["dst_lg"] = df.dst.map(league).fillna("untracked")
# a move between two different leagues (a move between two untracked clubs is of unknown status)
df["cross"] = (df.src_lg != df.dst_lg) | ((df.src_lg == "untracked") & (df.dst_lg == "untracked"))
df = df.sort_values(["player_id", "date"]).reset_index(drop=True)
nxt = df.groupby("player_id")[["src", "dst", "date", "fee"]].shift(-1)
WINDOW = 730
B = 1000

# %% [markdown]
# ## 1. Purchases resold for a fee within two years

# %%
# four purchases of players without a recorded position are left out: as a category of their own they stop the logit converging
pur = df[df.paid & df.age.between(15, 42) & df.position.ne("Missing")].copy()
gap = (nxt.loc[pur.index, "date"] - pur.date).dt.days
pur["resold"] = ((nxt.loc[pur.index, "src"] == pur.dst) & (nxt.loc[pur.index, "fee"] > 0) & (gap <= WINDOW)).astype(int)
pur["resold_abroad"] = (pur.resold.astype(bool) & ~nxt.loc[pur.index, "dst"].isin(SAUDI)).astype(int)
pur["log_fee"] = np.log(pur.fee)
pur["mv_known"] = (pur.mv.notna() & (pur.mv > 0)).astype(int)
pur["log_mv"] = np.where(pur.mv_known == 1, np.log(pur.mv.where(pur.mv > 0, 1)), 0.0)
# buyer's league tier; Saudi clubs are given the tier of other tracked (non-Big-5) leagues
GROUP = clubs.set_index("club_id")["group"].to_dict()
pur["tier"] = pur.dst.map(GROUP).fillna("Untracked").replace({"Saudi": "Other tracked"})
pur["observed"] = pur.date + pd.Timedelta(days=WINDOW) <= SNAPSHOT
pur = pur[pur.observed & pur.season.between(2014, 2023)]
saudi = pur[pur.dst.isin(SAUDI) & ~pur.src.isin(SAUDI) & (pur.season == 2023)]
market = pur[~pur.dst.isin(SAUDI)]
print(f"market purchases: {len(market):,}, resold {market.resold.mean():.3f}; "
      f"Saudi 2023/24 purchases: {len(saudi)}, resold {saudi.resold.sum()} ({saudi.resold_abroad.sum()} to clubs outside the league)")
print("median age, market vs Saudi:", market.age.median().round(1), saudi.age.median().round(1),
      "| median fee (EUR m):", (market.fee.median() / 1e6).round(2), (saudi.fee.median() / 1e6).round(2))

# %%
MODELS = {
    "market average": "resold ~ C(season)",
    "age": "resold ~ age + I(age**2) + C(season)",
    "full": "resold ~ age + I(age**2) + log_fee + log_mv + mv_known + C(position) + C(tier) + cross + C(season)",
}


def expected(fit_df, target, formula):
    m = smf.logit(formula, data=fit_df).fit(disp=0, maxiter=100)
    assert m.mle_retvals["converged"], formula
    return m.predict(target).to_numpy()


rows, P = [], {}
for name, f in MODELS.items():
    p = expected(market, saudi, f)
    P[name] = p
    rows.append({"model": name, "expected": p.sum(), "observed": int(saudi.resold.sum()), "n": len(saudi)})
print(pd.DataFrame(rows).round(2))

# %%
rng = np.random.default_rng(8)
boot = {k: [] for k in MODELS}
for b in range(B):
    m_b = market.sample(len(market), replace=True, random_state=rng.integers(1 << 31))
    s_b = saudi.sample(len(saudi), replace=True, random_state=rng.integers(1 << 31))
    for name, f in MODELS.items():
        boot[name].append(expected(m_b, s_b, f).sum())
obs_boot = [saudi.sample(len(saudi), replace=True, random_state=s).resold.sum() for s in range(B)]


def count_cdf(p):
    """P(count <= k) for a sum of independent sales with probabilities p."""
    pmf = np.array([1.0])
    for q in p:
        pmf = np.convolve(pmf, [1 - q, q])
    return pmf.cumsum()


def null_p(p, obs):
    """Exact chance of at most `obs` sales at the predicted (market) probabilities."""
    return float(count_cdf(p)[obs])


res = pd.DataFrame([{
    "basis": "purchases", "model": k, "n": len(saudi), "observed": int(saudi.resold.sum()),
    "expected": P[k].sum(), "expected_lo": np.percentile(boot[k], 2.5), "expected_hi": np.percentile(boot[k], 97.5),
    "observed_lo": np.percentile(obs_boot, 2.5), "observed_hi": np.percentile(obs_boot, 97.5),
    "p_null": null_p(P[k], int(saudi.resold.sum())),
    "market_rate": market.resold.mean(), "n_market": len(market),
    "median_age_saudi": saudi.age.median(), "median_age_market": market.age.median(),
    "resold_abroad": int(saudi.resold_abroad.sum()),
} for k in MODELS])
res.round(3)

# %% [markdown]
# ## 2. Check: departures that carry a fee
# The Saudi departures of 2023/24–2025/26 (notebook 03) are permanent moves from a Saudi club to a
# club outside the league. The market null uses every other move from a club in a tracked league to a
# club outside that league in the same seasons, with the player's age, position and market value.

# %%
# departures with no recorded position are dropped: as a category of their own they stop the logit converging
dep = df[(df.src_lg != "untracked") & df.cross & df.season.isin([2023, 2024, 2025]) & df.age.between(15, 42)
         & (df.position != "Missing")].copy()
dep["with_fee"] = (dep.fee > 0).astype(int)
dep["mv_known"] = dep.mv.notna() & (dep.mv > 0)
dep["log_mv"] = np.where(dep.mv_known, np.log(dep.mv.where(dep.mv > 0, 1)), 0.0)
sa_dep = dep[dep.src.isin(SAUDI)]
mk_dep = dep[~dep.src.isin(SAUDI)]
print(f"Saudi departures: {len(sa_dep)}, with fee {sa_dep.with_fee.sum()}; "
      f"market departures {len(mk_dep):,}, with fee {mk_dep.with_fee.mean():.3f}")
DEP_MODELS = {
    "market average": "with_fee ~ C(season)",
    "age": "with_fee ~ age + I(age**2) + C(season)",
    "full": "with_fee ~ age + I(age**2) + log_mv + mv_known + C(position) + C(season)",
}
Pd, bootd = {}, {k: [] for k in DEP_MODELS}
for k, f in DEP_MODELS.items():
    Pd[k] = expected(mk_dep, sa_dep, f)
for b in range(B):
    m_b = mk_dep.sample(len(mk_dep), replace=True, random_state=rng.integers(1 << 31))
    s_b = sa_dep.sample(len(sa_dep), replace=True, random_state=rng.integers(1 << 31))
    for k, f in DEP_MODELS.items():
        bootd[k].append(expected(m_b, s_b, f).sum())
obs_d = int(sa_dep.with_fee.sum())
obs_bootd = [sa_dep.sample(len(sa_dep), replace=True, random_state=s).with_fee.sum() for s in range(B)]
res_d = pd.DataFrame([{
    "basis": "departures", "model": k, "n": len(sa_dep), "observed": obs_d,
    "expected": Pd[k].sum(), "expected_lo": np.percentile(bootd[k], 2.5), "expected_hi": np.percentile(bootd[k], 97.5),
    "observed_lo": np.percentile(obs_bootd, 2.5), "observed_hi": np.percentile(obs_bootd, 97.5),
    "p_null": null_p(Pd[k], obs_d), "market_rate": mk_dep.with_fee.mean(), "n_market": len(mk_dep),
    "median_age_saudi": sa_dep.age.median(), "median_age_market": mk_dep.age.median(), "resold_abroad": np.nan,
} for k in DEP_MODELS])
out = pd.concat([res, res_d], ignore_index=True)
out.to_csv(style.TAB / "saudi_resale_model.csv", index=False)
out.round(3)

# %% [markdown]
# ## 3. Undisclosed fees
# Transfermarkt leaves some fees blank ("?"). The counts above treat a blank as "no fee recorded", for Saudi clubs
# and for the market alike, but a blank could hide a fee. Two checks: how common blanks are, overall and among
# players worth at least EUR 1m, and the two comparisons above with every move whose fee is blank left out
# (departures), or with every blank onward move of a Saudi purchase counted as a resale (purchases: the worst case
# for the sink). The second source, which supplies the players that the main dataset leaves out, writes 0 for free
# and for undisclosed alike, so how common blanks are is measured on the main dataset's own players.

# %%
study = df[df.season.between(2014, 2025)]
main_ids = set(load_raw(fill=False)["transfers"].player_id)
known = study[study.player_id.isin(main_ids)]
worth = known[known.mv >= 1e6]
sa_out = study[study.src.isin(SAUDI) & ~study.dst.isin(SAUDI) & (study.season >= 2023)]
dk, mk_k, sa_k = dep[dep.fee.notna()], mk_dep[mk_dep.fee.notna()], sa_dep[sa_dep.fee.notna()]
p_known = expected(mk_k, sa_k, DEP_MODELS["full"])
nx_s = nxt.loc[saudi.index]
left = (nx_s.src == saudi.dst) & ((nx_s.date - saudi.date).dt.days <= WINDOW)
blank = int((left & nx_s.fee.isna()).sum())
nx_m = nxt.loc[market.index]
left_m = (nx_m.src == market.dst) & ((nx_m.date - market.date).dt.days <= WINDOW)
# How many of the undisclosed Saudi departures would have to be sales before the shortfall stops being clear (p > 0.05)?
hidden = next(k for k in range(len(sa_dep) - obs_d + 1) if null_p(Pd["full"], obs_d + k) > 0.05)
und = pd.DataFrame([{
    "saudi_out_players": sa_out.player_id.nunique(), "dep_blank": int(sa_dep.fee.isna().sum()), "dep_hidden_sales": hidden,
    "dep_hidden_p": null_p(Pd["full"], obs_d + hidden),
    "blank_all": known.fee.isna().mean(), "blank_worth_1m": worth.fee.isna().mean(),
    "blank_first": known[known.season == 2014].fee.isna().mean(), "blank_last": known[known.season == 2025].fee.isna().mean(),
    "saudi_out": len(sa_out), "saudi_out_blank": int(sa_out.fee.isna().sum()), "saudi_out_free": int((sa_out.fee == 0).sum()),
    "saudi_out_fee": int((sa_out.fee > 0).sum()), "market_out_blank": mk_dep.fee.isna().mean(),
    "known_n": len(sa_k), "known_obs": int(sa_k.with_fee.sum()), "known_exp": p_known.sum(),
    "known_p": null_p(p_known, int(sa_k.with_fee.sum())),
    "purchases_left": int(left.sum()), "purchases_blank": blank, "resales_worst_case": int(saudi.resold.sum()) + blank,
    "worst_p": null_p(P["full"], int(saudi.resold.sum()) + blank),
    "market_blank_onward": (left_m & nx_m.fee.isna()).mean()}])
und.to_csv(style.TAB / "undisclosed_fees.csv", index=False)
und.T.round(3)


# %% [markdown]
# ## 4. Follow-up, prediction interval and calibration of the resale model
# * **Follow-up.** Every Saudi purchase has its full 730 days inside the data. A few market purchases do not: the second
#   source was compiled in October 2025, so its players' last moves can be missing. The model is refitted without them.
# * **Two intervals.** The bootstrap interval above is for the *expected* number of resales. The number that would be
#   *observed* also varies by chance: its 95% prediction interval comes from the exact distribution of a sum of
#   independent sales with the predicted probabilities.
# * **p-value.** The exact one, and the average over refits on bootstrap samples of the market
#   (cohort fixed), which adds the uncertainty of the fitted probabilities.
# * **Calibration.** Five-fold cross-validated predictions for the market, by tenth of predicted probability.

# %%
SECOND_SOURCE_END = pd.Timestamp("2025-10-01")
FULL = MODELS["full"]


obs = int(saudi.resold.sum())
cdf = count_cdf(P["full"])
short = ~market.player_id.isin(main_ids) & (market.date + pd.Timedelta(days=WINDOW) > SECOND_SOURCE_END)
short_sa = ~saudi.player_id.isin(main_ids) & (saudi.date + pd.Timedelta(days=WINDOW) > SECOND_SOURCE_END)
p_full = expected(market[~short], saudi, FULL)
rng4 = np.random.default_rng(4)
p_refit = [count_cdf(expected(market.iloc[rng4.integers(0, len(market), len(market))], saudi, FULL))[obs] for _ in range(300)]
fold, cv = rng4.permutation(len(market)) % 5, np.zeros(len(market))
for k in range(5):
    cv[fold == k] = expected(market[fold != k], market[fold == k], FULL)
tenth = pd.qcut(cv, 10, labels=False)
cal = pd.DataFrame({"predicted": cv, "observed": market.resold.to_numpy()}).groupby(tenth).mean()
raw_sa = df[df.paid & df.dst.isin(SAUDI) & ~df.src.isin(SAUDI) & (df.season == 2023)]
dep_no_last = dep[dep.season < 2025]
s_nl, m_nl = dep_no_last[dep_no_last.src.isin(SAUDI)], dep_no_last[~dep_no_last.src.isin(SAUDI)]
p_nl = expected(m_nl, s_nl, DEP_MODELS["full"])
checks = pd.DataFrame([{
    "saudi_purchases": len(raw_sa), "saudi_in_model": len(saudi), "saudi_short": int(short_sa.sum()), "market_short": int(short.sum()),
    "market_no_value": int((market.mv_known == 0).sum()), "p_exact": cdf[obs], "p_with_refits": np.mean(p_refit),
    "predict_lo": int(np.searchsorted(cdf, 0.025)), "predict_hi": int(np.searchsorted(cdf, 0.975)),
    "expected_full_followup": p_full.sum(), "p_full_followup": count_cdf(p_full)[obs],
    "calibration_max_gap": (cal.predicted - cal.observed).abs().max(),
    "dep_no_last_n": len(s_nl), "dep_no_last_obs": int(s_nl.with_fee.sum()), "dep_no_last_exp": p_nl.sum(),
    "dep_no_last_p": count_cdf(p_nl)[int(s_nl.with_fee.sum())]}])
checks.to_csv(style.TAB / "resale_checks.csv", index=False)
print(cal.round(3).T)
checks.T.round(4)
