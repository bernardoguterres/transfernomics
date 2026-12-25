# %% [markdown]
# # 13 · Who decides: Gulf owners and players' agents
# Two features of the buyer side that the network treats as anonymous: who owns the buying club, and who
# represents the player.
#
# **Ownership** (`data/external/gulf_ownership.csv`, with dates and sources). Clubs controlled from the Gulf,
# in four groups: *state* (Manchester City, PSG, Newcastle, Eupen), *Saudi state* (the four PIF clubs,
# Al-Qadsiah under Aramco and Neom SC, from June 2023), the *City Football Group's other clubs*, and *private*
# Gulf owners (Málaga, Sheffield United, Almería, Leeds, Nottingham Forest). Minority stakes are left out.
# A move counts for a group only if its date falls inside the ownership period. Window: 2014/15-2025/26.
#
# Tests:
# 1. *Share of all recorded fees* paid by each group, by season.
# 2. *Price premium*: log(fee / market value) with the player controls of Eq. 2 (age, age^2, position) and
#    fixed effects for season x buyer's league, so each group is compared with other buyers of its own league
#    in the same season; 95% intervals clustered by buyer.
# 3. *Sink index* (Eq. 3) of each club over its ownership period, against the 20 biggest-spending clubs
#    without a Gulf owner in the same years: big buyers resell less than small ones, so the right comparison
#    is with other big buyers, not with the league. The fees-received / fees-paid ratio against the league
#    median is kept for reference.
# 4. *Same club before and after*: spending rank within its league in the three seasons before the takeover
#    and the seasons after (takeovers from 2017 on, so both sides are well covered).
#
# **Agents** (`data/external/agents_at_transfer.csv`). For each of the 63 large or famous moves of notebook 12,
# the agent at the time of the move, from the FA's published intermediary registers where the buyer is
# English and from press reports otherwise; the source of every row is in the file. Transfermarkt's agent
# field is the *current* agent and is not used.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact

ROOT = pathlib.Path.cwd().parent
TAB = ROOT / "tables"
t = pd.read_csv(ROOT / "data/processed/transfers_clean.csv.gz", parse_dates=["date"])
cl = pd.read_csv(ROOT / "data/raw/clubs.csv.gz")[["club_id", "name", "domestic_competition_id"]]
LG = dict(zip(cl.club_id, cl.domestic_competition_id))
own = pd.read_csv(ROOT / "data/external/gulf_ownership.csv", parse_dates=["start", "end"])
own = own[~own.group.str.startswith("minority")].copy()
own["g"] = own.group.str.split(" ").str[0]
O = {r.club_id: r for r in own.itertuples()}
S0, S1 = 2014, 2025
PEER_MIN = 20e6   # peers must have paid at least this much in the same years
ELITE_N = 20      # biggest spenders without a Gulf owner, for the sink comparison


def grp(c, d):
    r = O.get(c)
    if r is not None and d >= r.start and (pd.isna(r.end) or d < r.end):
        return r.g
    return "other"


p = t[(t.paid == 1) & (t.fee > 0) & t.season.between(S0, S1)].copy()
p["bg"] = [grp(c, d) for c, d in zip(p.dst, p.date)]
p["blg"] = p.dst.map(LG)
print(own[["club", "g", "start", "end"]].to_string(index=False))

# %% [markdown]
# ## 1. Share of all recorded fees

# %%
w = p.pivot_table(index="season", columns="bg", values="fee", aggfunc="sum").fillna(0)
share = w.div(w.sum(axis=1), axis=0)
share["gulf"] = 1 - share["other"]
share = share.drop(columns="other")
share.to_csv(TAB / "owner_fee_share.csv")
(100 * share).round(1)

# %% [markdown]
# ## 2. Price premium relative to the buyer's league and season

# %%
q = p[(p.mv > 0) & p.blg.notna()].copy()
pl = pd.read_csv(ROOT / "data/raw/players.csv.gz", usecols=["player_id", "date_of_birth", "position"])
q = q.merge(pl, on="player_id", how="left")
q["age"] = (q.date - pd.to_datetime(q.date_of_birth, errors="coerce")).dt.days / 365.25
q["position"] = q.position.fillna("Missing")
q = q[q.age.between(15, 42)]
q["lp"] = np.log(q.fee / q.mv)
q["sl"] = q.season.astype(str) + "_" + q.blg
for g in ["state", "saudi_state", "cfg", "private"]:
    q[g] = (q.bg == g).astype(int)
m = smf.ols("lp ~ state + saudi_state + cfg + private + age + I(age**2) + C(position) + C(sl)", data=q).fit(
    cov_type="cluster", cov_kwds={"groups": q.dst})
rows = []
for g in ["state", "saudi_state", "cfg", "private"]:
    lo, hi = m.conf_int().loc[g]
    rows.append(dict(group=g, moves=int(q[g].sum()), clubs=q[q[g] == 1].dst.nunique(), coef=m.params[g],
                     lo=lo, hi=hi, p=m.pvalues[g], ratio=np.exp(m.params[g])))
prem = pd.DataFrame(rows)
# state group without Eupen: the three large clubs only
q["big3"] = q.dst.isin([281, 583, 762]).astype(int) * q.state
m3 = smf.ols("lp ~ big3 + saudi_state + cfg + private + age + I(age**2) + C(position) + C(sl)", data=q[(q.state == 0) | (q.big3 == 1)]).fit(
    cov_type="cluster", cov_kwds={"groups": q[(q.state == 0) | (q.big3 == 1)].dst})
lo, hi = m3.conf_int().loc["big3"]
prem.loc[len(prem)] = dict(group="state_big3", moves=int(q.big3.sum()), clubs=3, coef=m3.params["big3"], lo=lo,
                           hi=hi, p=m3.pvalues["big3"], ratio=np.exp(m3.params["big3"]))
prem.to_csv(TAB / "owner_premium.csv", index=False)
prem.round(3)

# %% [markdown]
# ## 3. Resale and 4. the same club before and after its takeover

# %%
sp = p.groupby(["dst", "season"]).fee.sum()
rows = []
for r in own.itertuples():
    lg = LG.get(r.club_id)
    a, b = max(r.start, pd.Timestamp(f"{S0}-07-01")), (r.end if pd.notna(r.end) else pd.Timestamp("2100-01-01"))
    win = (p.date >= a) & (p.date < b)
    paid, rec = p[win & (p.dst == r.club_id)].fee.sum(), p[win & (p.src == r.club_id)].fee.sum()
    peers = [x for x, l in LG.items() if l == lg and x not in O]
    pr = [p[win & (p.src == x)].fee.sum() / p[win & (p.dst == x)].fee.sum() for x in peers
          if p[win & (p.dst == x)].fee.sum() >= PEER_MIN]
    sink = lambda c: (lambda fi, fo: (fi - fo) / (fi + fo) if fi + fo > 0 else np.nan)(
        p[win & (p.dst == c)].fee.sum(), p[win & (p.src == c)].fee.sum())
    elite = p[win & ~p.dst.isin(list(O))].groupby("dst").fee.sum().nlargest(ELITE_N).index
    es = np.array([sink(x) for x in elite])
    d = dict(club=r.club, group=r.g, league=lg, start=r.start.date(), paid_m=paid / 1e6, received_m=rec / 1e6,
             sink=sink(r.club_id), elite_median_sink=np.median(es), elite_n=len(es),
             elite_above=int((es >= sink(r.club_id)).sum()),
             ratio=rec / paid if paid else np.nan, peer_min_fee_m=PEER_MIN / 1e6, peer_median=np.median(pr) if pr else np.nan, peers=len(pr))
    s0 = r.start.year if r.start.month >= 7 else r.start.year - 1     # season in which the takeover falls
    if r.start.year >= 2017 and lg is not None:
        pre = range(s0 - 3, s0)
        post = range(s0 + 1, min(s0 + 4, S1 + 1))                    # first full season under the new owner on
        pool = peers + [r.club_id]
        avg = lambda x, yrs: np.mean([sp.get((x, y), 0) for y in yrs])
        rk = lambda yrs: pd.Series({x: avg(x, yrs) for x in pool}).rank(ascending=False, method="min")[r.club_id]
        d.update(rank_pre=rk(pre), rank_post=rk(post), n_league=len(pool),
                 spend_pre_m=avg(r.club_id, pre) / 1e6, spend_post_m=avg(r.club_id, post) / 1e6)
    rows.append(d)
oc = pd.DataFrame(rows)
oc.to_csv(TAB / "owner_clubs.csv", index=False)
oc.round(2)

# %% [markdown]
# ## 5. Agents at the time of the move

# %%
ag = pd.read_csv(ROOT / "data/external/agents_at_transfer.csv")
named = ag.agent_at_transfer.notna()
txt = (ag.agent_at_transfer.fillna("") + " " + ag.agency.fillna(""))
ag["kind"] = np.select([~named, ag.family.eq("yes"), txt.str.contains("Mendes|Gestifute"),
                        txt.str.contains("Raiola")], ["unknown", "family", "mendes", "raiola"], "other")
gulf_start = {"PSG": 2011, "Man City": 2008, "Newcastle": 2021, "Al-Hilal": 2023, "Al-Nassr": 2023,
              "Al-Ittihad": 2023, "Al-Ahli": 2023}
ag["gulf"] = [s >= gulf_start.get(b, 9999) for b, s in zip(ag.buyer, ag.season)]
k = ag[named]
fm = k.kind.isin(["family", "mendes"])
tab = [[int((fm & k.gulf).sum()), int((~fm & k.gulf).sum())], [int((fm & ~k.gulf).sum()), int((~fm & ~k.gulf).sum())]]
summ = dict(moves=len(ag), named=int(named.sum()), fa=int((ag.source.fillna("") + ag.note.fillna("")).str.contains("thefa.com|FA register").sum()),
            family=int((ag.kind == "family").sum()), mendes=int((ag.kind == "mendes").sum()),
            raiola=int((ag.kind == "raiola").sum()),
            gulf_named=int(k.gulf.sum()), gulf_fm=tab[0][0], other_named=int((~k.gulf).sum()), other_fm=tab[1][0],
            fisher_p=fisher_exact(tab)[1],
            other_agencies_max=int(k[k.kind == "other"].agency.value_counts().max()))
pd.Series(summ).to_csv(TAB / "agents_summary.csv", header=["value"])
pd.Series(summ)
