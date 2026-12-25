# %% [markdown]
# # 18 · Did the clubs that the money reached change partners?
# The step test has twelve seasons, so it can neither confirm nor exclude a change. Clubs are far more numerous.
# Here the unit is the club: at one date, clubs that a shock's money reached are compared with all other clubs.
#
# * **Saudi surge (2023/24):** exposed clubs sold a player to a Saudi club for a fee in 2023/24–2024/25. The Saudi
#   clubs and every link with them are removed first, so an effect must show in the links among other clubs.
# * **Neymar (2017/18):** exposed clubs received money from his fee in the follow-the-money cascade within the two
#   seasons compared (the cascade itself runs for 24 months, into a third season).
#
# Outcomes per club, on all permanent moves, two seasons before against two from the date: share of partners it
# already had, change in local clustering, change in the share of two-way partners, log change in the number of
# partners. The regression holds fixed the league, the number of partners and the fees earned and spent before.
#
# **Placebos.** Clubs reached by money are active sellers, so a difference need not come from the shock. (1) The
# Saudi effect is compared with those of 200 random groups of 21 other clubs with similar total fees, and with
# the same clubs at three earlier dates (`lead_change` tests whether their lead over similar clubs changed). (2) Neymar's is compared with those of the other large sales.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import style
from networks import load_clean
from cascade import benchmark_sales, trace
from exposure import OUTCOMES, club_changes, exposure_effect, lead_change, sellers_to

df, clubs = load_clean()
league = clubs.set_index("club_id").league.to_dict()
SAUDI = set(clubs[clubs.group == "Saudi"].club_id)
N_SETS = 200

# %% [markdown]
# ## Saudi surge

# %%
rows = []
exposed = sellers_to(df, SAUDI, 2023)
base = {t: club_changes(df, league, t, drop=SAUDI) for t in (2017, 2019, 2021, 2023)}
for t, c in base.items():
    rows.append(exposure_effect(c, exposed).assign(event="Saudi", date=t).reset_index())

# %%
lead = lead_change(base, exposed, 2023)
lead.to_frame().T.round(6).to_csv(style.TAB / "exposed_lead_change.csv", index=False)
lead.round(4)

# %%
w = df[df.paid & df.season.isin([2023, 2024, 2025])]
strength = w.groupby("src").fee.sum().add(w.groupby("dst").fee.sum(), fill_value=0)
other = strength[~strength.index.isin(SAUDI)]
bins = pd.qcut(other.rank(method="first"), 20, labels=False)
edges = other.groupby(bins).max().to_numpy()
need = pd.Series(np.minimum(np.searchsorted(edges, strength[strength.index.isin(SAUDI)]), 19)).value_counts().sort_index()

def matched_group(seed):
    rng = np.random.default_rng(seed)
    pick = set(np.concatenate([rng.choice(other.index[bins == b], n, replace=False) for b, n in need.items()]))
    c = club_changes(df, league, 2023, drop=pick)
    c = c[~c.club.isin(SAUDI)]
    return exposure_effect(c, sellers_to(df, pick, 2023))

saudi_sets = [matched_group(s) for s in range(N_SETS)]
saudi_placebo = pd.DataFrame([e.effect.rename(s) for s, e in enumerate(saudi_sets)])

# %% [markdown]
# ## Neymar and the other large sales

# %%
paid = df[df.paid]
sales = benchmark_sales(paid, df.date.max())
sales = sales[sales.season >= 2016]
changes = {t: club_changes(df, league, t) for t in sorted(sales.season.unique())}

def sale_effect(i, after=True):
    r = sales.loc[i]
    flows = trace(paid, int(r.src), int(r.dst), r.fee, r.date, seed_index=i)
    c = changes[r.season]
    got = flows[flows.hop > 0]
    got = got[df.season.loc[got.idx].to_numpy() <= r.season + 1]  # reached within the two seasons compared
    return exposure_effect(c[~c.club.isin([r.src, r.dst])], set(got.receiver) - {r.src, r.dst}, after)

effects = {i: sale_effect(i) for i in sales.index}
ney = sales.index[sales.player_name.str.contains("Neymar") & (sales.season == 2017)][0]
rows.append(effects[ney].assign(event="Neymar", date=2017).reset_index())
sale_placebo = pd.DataFrame({i: e.effect for i, e in effects.items() if i != ney}).T

# %% [markdown]
# **Are the intervals wide enough?** Clubs that trade with each other are not independent, which standard errors clustered
# by league capture only in part. If they were too small, the effects of the placebos would vary more than they imply.

# %%
def spread(tables):
    """Standard deviation of the placebo effects, and the median standard error reported for them."""
    effect = pd.DataFrame([e.effect for e in tables])
    se = pd.DataFrame([(e.ci_high - e.ci_low) / (2 * 1.959964) for e in tables])
    return pd.DataFrame({"n_placebo": len(tables), "sd_effects": effect.std(), "median_se": se.median(),
                         "ratio": effect.std() / se.median()})
width = pd.concat({"Saudi": spread(saudi_sets), "Neymar": spread([e for i, e in effects.items() if i != ney])},
                  names=["event", "outcome"]).reset_index()
width.round(6).to_csv(style.TAB / "exposed_interval_check.csv", index=False)
width.round(3)

# %%
# The same two comparisons with controls from before the date only: the number of partners after it could itself be an
# effect of the money.
pre = pd.concat([exposure_effect(base[2023], exposed, after=False).assign(event="Saudi", date=2023).reset_index(),
                 sale_effect(ney, after=False).assign(event="Neymar", date=2017).reset_index()])
pre.round(6).to_csv(style.TAB / "exposed_pre_controls.csv", index=False)
pre.round(3)

# %%
out = pd.concat(rows, ignore_index=True)
def share_below(r):
    if r.event == "Saudi" and r.date != 2023:
        return np.nan
    p = (saudi_placebo if r.event == "Saudi" else sale_placebo)[r.outcome]
    return (p < r.effect).mean()
out["placebo_share_below"] = out.apply(share_below, axis=1)
out["n_placebo"] = out.event.map({"Saudi": len(saudi_placebo), "Neymar": len(sale_placebo)})
out = out[["event", "date", "outcome", "effect", "ci_low", "ci_high", "mean_other", "n_exposed", "n_clubs", "placebo_share_below", "n_placebo"]]
out.round(6).to_csv(style.TAB / "exposed_clubs.csv", index=False)
out.round(3)
