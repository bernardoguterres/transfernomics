# %% [markdown]
# # 16 · Do clubs keep their partners?
# The seven topology metrics describe the pattern of the links. The research question asks *who trades with
# whom*, so here the partners themselves are followed, with the windows and the nine dates of the step test
# (two seasons before a date against the two from it).
#
# 1. **Repeated links.** Share of the links (seller → buyer) after a date that already existed before it, against
#    the share expected if the later network were rewired with the same degrees. A shock that rewires the market
#    lowers this share. Its denominator is the later links, so it does not say how many earlier links lasted: survival
#    (denominator: the earlier links; the rest dissolved) and the Jaccard overlap (either window) are given as well.
# 2. **League mixing.** Every link belongs to a pair (selling league → buying league; untracked clubs are one
#    group). The shift at a date is the total variation distance between the shares of these pairs before and after
#    it: the share of links that would have to change league pair. Two samples of links differ by chance, so we
#    subtract the mean over shuffles of the links between the two windows. That noise is smaller in the later,
#    larger networks, so the dates are ranked on equal numbers of links: at every date we draw as many links as
#    the smallest window has, 400 times. (`mix_shift` and `mix_excess` use all links and are not ranked.)
#
# Both on all clubs, on tracked clubs only, on the balanced panel, and without the Saudi clubs.

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import style
from networks import load_clean, SEASONS
from panel import keep_sets
from partners import links, mixing_shift, mixing_shift_equal, repeated_links

df, clubs = load_clean()
league = clubs.set_index("club_id").league.to_dict()
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]
N_SHUFFLE, N_REWIRE = 1000, 50

# %%
rows = []
for layer in ("paid", "movement"):
    base = df[df.paid] if layer == "paid" else df
    for net, keep in keep_sets(df, clubs).items():
        d = base if keep is None else base[base.src.isin(keep) & base.dst.isin(keep)]
        W = {t: (d[d.season.isin([t - 2, t - 1])], d[d.season.isin([t, t + 1])]) for t in DATES}
        n_a, n_b = (min(len(links(w[i])) for w in W.values()) for i in (0, 1))
        for t in DATES:
            a, b = W[t]
            rep = repeated_links(a, b, n_null=N_REWIRE if layer == "paid" else 10)
            mix = mixing_shift(a, b, league, N_SHUFFLE, seed=t)
            rows.append({"layer": layer, "network": net, "date": t, **rep, **mix,
                         "mix_equal": mixing_shift_equal(a, b, league, n_a, n_b, seed=t)})
res = pd.DataFrame(rows)
g = res.groupby(["layer", "network"])
res["rank_mixing"] = g.mix_equal.rank(ascending=False, method="min").astype(int)
res["rank_new_links"] = g.repeated.rank(method="min").astype(int)      # 1 = the fewest repeated links
res["rank_survival"] = g.survival.rank(method="min").astype(int)       # 1 = the fewest earlier links that lasted
res["rank_jaccard"] = g.jaccard.rank(method="min").astype(int)
res.to_csv(style.TAB / "partners.csv", index=False)
res[res.date.isin([2017, 2023])].round(3)

# %%
res.pivot_table(index=["layer", "network"], columns="date", values="repeated").round(3)

# %%
res.pivot_table(index=["layer", "network"], columns="date", values=["survival", "jaccard"]).round(3)

# %%
res.pivot_table(index=["layer", "network"], columns="date", values="mix_equal").round(4)

# %% [markdown]
# ## The step test on the movement layer
# The main panel uses fee-paying transfers, but many Saudi signings were free. The movement layer counts every
# permanent move. Same seven topology metrics, dates, windows and rule (at least 5% of the raw level, and one of
# the two largest steps on all clubs, on tracked clubs and on the balanced panel), with 200 randomisations.

# %%
from panel import FILE_MOVEMENT, TOPO, load_panels, step_pct, step_rank

M = load_panels(FILE_MOVEMENT)
rows = []
for m in TOPO:
    for t in DATES:
        pct = step_pct(M["baseline"], m, t)
        rk = {f"rank_{n}": step_rank(M[n][m], t)[1] for n in ("baseline", "tracked", "balanced", "no_saudi")}
        rows.append({"metric": m, "date": t, "pct_change": pct, **rk,
                     "passes": abs(pct) >= 0.05 and max(rk["rank_baseline"], rk["rank_tracked"], rk["rank_balanced"]) <= 2})
mv = pd.DataFrame(rows)
mv.to_csv(style.TAB / "movement_steps.csv", index=False)
print(mv.groupby("date").agg(moved=("rank_baseline", lambda r: (r <= 2).sum()), robust=("passes", "sum")))
mv[mv.date.isin([2017, 2023]) & ((mv.rank_baseline <= 2) | mv.passes)].round(3)
