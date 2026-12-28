# %% [markdown]
# # 02 · Part A — The Neymar money shock (Barcelona → PSG, €222m, 3 Aug 2017)
# **H1:** a price shock. The money cascaded through the existing elite core and inflated fees,
# more so close to the shock in the network, while the topology barely changed.
#
# * A1 Follow-the-money cascade, compared with the cascades of every other large sale
# * A2 Did fee inflation spread by network distance from PSG/Barcelona? (difference-in-differences + placebos)
# * A3 Did the elite core change? (rich-club, money concentration, k-core)

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from IPython.display import Image
import style; style.apply()
from networks import load_clean, build_graph, season_graphs, club_names, SEASONS, season_label
from metrics import undirected_simple, rich_club_top, weighted_rich_club_top, strength_concentration, gini
from nulls import rewire_undirected, shuffle_weights
from cascade import benchmark_sales, trace, summarise
from clean import SNAPSHOT, load_raw

df, clubs = load_clean()
names = club_names(df)
league = clubs.set_index("club_id").league.to_dict()
group = clubs.set_index("club_id").group.to_dict()
paid = df[df.paid].copy()
PSG = int(df.loc[df.to_name.eq("PSG"), "dst"].mode()[0])
BAR = int(df.loc[df.from_name.eq("Barcelona"), "src"].mode()[0])
seed = paid[(paid.player_name == "Neymar") & (paid.season == 2017)].iloc[0]
print(names[PSG], PSG, names[BAR], BAR, seed.fee)

# %%
# The previous world record (largest fee before Neymar's transfer), for context in the report
prev = paid[paid.date < seed.date].sort_values("fee", ascending=False).iloc[0]
pd.Series({"player": prev.player_name, "from": prev.from_name, "to": prev.to_name, "season": season_label(prev.season),
           "fee_m": prev.fee / 1e6, "neymar_multiple": seed.fee / prev.fee}).to_csv(style.TAB / "record_before_neymar.csv")
prev[["date", "player_name", "from_name", "to_name", "fee"]]

# %% [markdown]
# ## A1. Where did the €222m go?

# %%
ney = trace(paid, BAR, PSG, seed.fee, seed.date, seed_index=seed.name)
ney["payer_name"] = ney.payer.map(names); ney["receiver_name"] = ney.receiver.map(names)
ney["receiver_group"] = ney.receiver.map(lambda c: group.get(c, "Untracked"))
ney_sum = summarise(ney, league)
per_hop = ney.groupby("hop").agg(eur_m=("amount", lambda x: x.sum() / 1e6), transfers=("amount", "size"),
                                 clubs=("receiver", "nunique"))
per_hop.to_csv(style.TAB / "neymar_cascade_per_hop.csv")
first = ney[ney.hop == 1].assign(fee=lambda x: x.idx.map(paid.fee))          # what Barcelona bought, and the part the fee covers
first.assign(amount_m=first.amount / 1e6, fee_m=first.fee / 1e6)[["player", "receiver_name", "fee_m", "amount_m"]].sort_values(
    "fee_m", ascending=False).to_csv(style.TAB / "neymar_first_step.csv", index=False)
print(ney_sum)
per_hop.round(1)

# %%
top = ney[ney.hop.between(1, 2)].sort_values("amount", ascending=False).head(15)
top[["hop", "payer_name", "receiver_name", "player", "amount", "date"]].assign(amount=lambda d: (d.amount / 1e6).round(1))

# %% [markdown]
# ### Figure: the first three steps of the cascade

# %%
def cascade_figure(flows, fname, max_hop=3, min_amount=8e6, title=None, width_in=0.97 * style.TEXT_WIDTH, fs=9.5):
    """Layered flow diagram: one column per cascade step. Drawn at the width it is printed (`width_in`), with
    data units equal to inches, so labels print at `fs` points. Every club in a column is drawn as a box of the
    same width (light fill, a strip in its league-group colour), so every link leaves its payer's box at the
    same x and enters the receiver's box at the same x. Within each column clubs are ordered by the
    money-weighted position of the clubs that paid them, so links cross as little as possible."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch, FancyBboxPatch
    short = {"Werder Bremen": "W. Bremen", "Dynamo Kyiv": "Dyn. Kyiv"}
    f = flows[(flows.hop <= max_hop) & ((flows.amount >= min_amount) | (flows.hop == 0))].copy()
    kept = {(0, int(f[f.hop == 0].receiver.iloc[0]))}
    rows = [f[f.hop == 0].iloc[0]]
    for h in range(1, max_hop + 1):
        for _, r in f[f.hop == h].iterrows():
            if (h - 1, r.payer) in kept:
                kept.add((h, r.receiver)); rows.append(r)
    f = pd.DataFrame(rows)
    payer0 = int(f[f.hop == 0].payer.iloc[0])
    order = {(-1, payer0): 0.0}
    cols = {-1: [payer0]}
    for h in range(0, max_hop + 1):
        g = f[f.hop == h]
        recv = g.groupby("receiver").amount.sum()
        bary = g.assign(py=g.payer.map(lambda c: order.get((h - 1, c), 0.0)))
        bary = (bary.py * bary.amount).groupby(bary.receiver).sum() / recv
        clubs_h = sorted(recv.index, key=lambda c: (bary[c], -recv[c]))
        cols[h] = clubs_h
        n = len(clubs_h)
        for i, c in enumerate(clubs_h):
            order[(h, c)] = float(i - (n - 1) / 2)
    nmax = max(len(v) for v in cols.values())
    PITCH = 2.15 * fs / 72          # vertical distance between box centres, inches (two text lines + gap)
    BH = 0.90 * PITCH               # box height
    height = nmax * PITCH + 0.2
    fig = plt.figure(figsize=(width_in, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_in); ax.set_ylim(height / 2, -height / 2)
    def label(h, c):
        amt = f[(f.hop == h) & (f.receiver == c)].amount.sum()
        nm = names.get(c, c); nm = short.get(nm, nm)
        return nm, (f"€{amt / 1e6:.0f}m" if h >= 0 else "")
    rend = fig.canvas.get_renderer()
    def text_w(txt, bold=False):  # rendered width in inches
        if not txt: return 0.0
        t = ax.text(0, 0, txt, fontsize=fs, fontweight="bold" if bold else "normal")
        w = t.get_window_extent(rend).width / fig.dpi; t.remove(); return w
    PADL, PADR = 0.09, 0.07
    W = {h: max(max(text_w(label(h, c)[0]), text_w(label(h, c)[1], True)) for c in cols[h]) + PADL + PADR
         for h in cols}
    GAPX = (width_in - sum(W.values())) / (len(cols) - 1)
    X = {}; x = 0.0
    for h in sorted(cols):
        X[h] = x; x += W[h] + GAPX
    for (h, c), yi in order.items():
        y = yi * PITCH
        name, amt = label(h, c)
        colr = style.GROUP_COLORS.get(group.get(c, "Untracked"), style.GREY)
        ax.add_patch(FancyBboxPatch((X[h], y - BH / 2), W[h], BH, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="#f4f3ef", ec="none", zorder=3))
        ax.add_patch(FancyBboxPatch((X[h], y - BH / 2), 0.03, BH, boxstyle="round,pad=0,rounding_size=0.01",
                                    fc=colr, ec="none", zorder=4))
        if amt:
            ax.text(X[h] + PADL, y - BH * 0.24, name, fontsize=fs, va="center", ha="left", color=style.INK, zorder=5)
            ax.text(X[h] + PADL, y + BH * 0.25, amt, fontsize=fs, va="center", ha="left", color=style.INK2,
                    fontweight="bold", zorder=5)
        else:
            ax.text(X[h] + PADL, y, name, fontsize=fs, va="center", ha="left", color=style.INK, zorder=5)
    wmax = f.amount.max()
    LW = 9.0  # line width (points) of the largest flow
    out_off = {}
    for (h, c) in order:
        g = f[(f.hop == h + 1) & (f.payer == c)].copy()
        if g.empty: continue
        g["ry"] = g.receiver.map(lambda v: order[(h + 1, v)])
        g = g.sort_values("ry")
        spread = BH * 0.7 if len(g) > 1 else 0.0
        offs = np.linspace(-spread / 2, spread / 2, len(g)) if len(g) > 1 else [0.0]
        for (_, rr), o in zip(g.iterrows(), offs):
            out_off[(h + 1, rr.payer, rr.receiver)] = o
    for _, rr in f.iterrows():
        h = rr.hop
        y0 = order[(h - 1, rr.payer)] * PITCH + out_off.get((h, rr.payer, rr.receiver), 0.0)
        y1 = order[(h, rr.receiver)] * PITCH
        x0, x1 = X[h - 1] + W[h - 1], X[h]
        xm = (x0 + x1) / 2
        path = Path([(x0, y0), (xm, y0), (xm, y1), (x1, y1)], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        ax.add_patch(PathPatch(path, fc="none", ec=style.BLUE, alpha=0.40, lw=0.5 + LW * rr.amount / wmax,
                               capstyle="butt", zorder=1))
    for h in sorted(cols):
        ax.text(X[h] + W[h] / 2, height / 2 - 0.02, "buyer" if h < 0 else f"step {h}", fontsize=fs,
                ha="center", va="top", color=style.INK2)
    ax.axis("off")
    present = {group.get(c, "Untracked") for (_, c) in order}
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, ms=5, label=g)
               for g, c in style.GROUP_COLORS.items() if g in present]
    handles.append(plt.Line2D([], [], color=style.BLUE, alpha=0.40, lw=4, label="money (line width)"))
    ax.legend(handles=handles, loc="lower left", ncol=len(handles), bbox_to_anchor=(0, 1.0), fontsize=fs,
              handlelength=1.4, handletextpad=0.5, columnspacing=0.9, borderaxespad=0.1, frameon=False)
    style.save(fig, fname)

cascade_figure(ney, "fig_neymar_cascade", max_hop=3, min_amount=9e6)
Image(str(style.FIG / "fig_neymar_cascade.png"))

# %% [markdown]
# ### Baseline: is Neymar's cascade unusually large for its size?
# Compare ten major sales per season with two years of follow-up available for every seed.
# Fit the benchmark to other sales and predict the focal sale out of sample.

# %%
seeds = benchmark_sales(paid, SNAPSHOT)
base = []
for i, r in seeds.iterrows():
    fl = trace(paid, int(r.src), int(r.dst), r.fee, r.date, seed_index=i)
    base.append({"seed_index": i, "date": r.date, "player": r.player_name, "season": r.season, "seller": names[r.src], "buyer": names[r.dst],
                 **summarise(fl, league)})
base = pd.DataFrame(base)
is_focal = base.seed_index.eq(seed.name)
other = base.loc[~is_focal]
fit = smf.ols("np.log1p(clubs_reached) ~ np.log(seed_fee) + season", data=other).fit()
base["resid_clubs"] = np.log1p(base.clubs_reached) - fit.predict(base)
fit_m = smf.ols("np.log1p(recirculated / 1e6) ~ np.log(seed_fee) + season", data=other).fit()
base["resid_money"] = np.log1p(base.recirculated / 1e6) - fit_m.predict(base)
base.to_csv(style.TAB / "cascade_baseline.csv", index=False)
nrow = base.loc[is_focal].iloc[0]
pct_c = (base.loc[~is_focal, "resid_clubs"] < nrow.resid_clubs).mean()
pct_m = (base.loc[~is_focal, "resid_money"] < nrow.resid_money).mean()
print(fit.summary().tables[1])
print(f"Neymar: clubs reached {nrow.clubs_reached}, multiplier {nrow.multiplier:.2f}; "
      f"residual percentile (clubs) {pct_c:.0%}, (money) {pct_m:.0%} of {len(base)} large sales")
base.sort_values("seed_fee", ascending=False).head(12).round(2)

# %%
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 3.0))
ax.scatter(base.seed_fee / 1e6, base.clubs_reached, s=18, color=style.GREY, alpha=0.7, label="Top-10 sales of each season")
xs = np.linspace(base.seed_fee.min(), base.seed_fee.max(), 100)
ax.plot(xs / 1e6, np.expm1(fit.params["Intercept"] + fit.params["np.log(seed_fee)"] * np.log(xs)
                           + fit.params["season"] * 2017), color=style.INK2, lw=1, ls="--", label="Fitted (season 17/18)")
OFFSETS = {"Neymar": (-10, 8, "right"), "Kylian Mbappé": (6, -12, "left"), "Ousmane Dembélé": (6, 2, "left"),
           "Philippe Coutinho": (-6, -12, "right"), "João Félix": (6, -4, "left"), "Jude Bellingham": (-6, 6, "right")}
for _, r in base.sort_values("seed_fee", ascending=False).head(6).iterrows():
    hl = r.player == "Neymar"
    dx, dy, ha = OFFSETS.get(r.player, (5, 3, "left"))
    ax.scatter(r.seed_fee / 1e6, r.clubs_reached, s=40 if hl else 22, color=style.BLUE if hl else style.INK2, zorder=3)
    ax.annotate(f"{r.player} ({season_label(r.season)})", (r.seed_fee / 1e6, r.clubs_reached), fontsize=8, ha=ha,
                xytext=(dx, dy), textcoords="offset points", color=style.INK)
ax.set_xscale("log"); ax.set_xlabel("Seed transfer fee (EUR m, log scale)")
ax.set_xticks([30, 50, 75, 100, 150, 200]); ax.set_xticklabels(["30", "50", "75", "100", "150", "200"])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_ylabel("Clubs reached by the cascade\n(24 months, ≤ 6 steps)")
ax.legend(loc="upper left")
style.save(fig, "fig_cascade_baseline")
Image(str(style.FIG / "fig_cascade_baseline.png"))

# %% [markdown]
# ### Did the money stay inside Europe's elite?
# Share of each cascade's recirculated money (steps ≥ 1) received by Big-5 clubs, for Neymar and for
# every other large sale in the baseline.

# %%
BIG5 = set(clubs[clubs.group == "Big-5"].club_id)
elite = []
for i, r in seeds.iterrows():
    fl = trace(paid, int(r.src), int(r.dst), r.fee, r.date, seed_index=i)
    g = fl[fl.hop > 0]
    if g.amount.sum() == 0:
        continue
    g12 = g[g.hop <= 2]
    elite.append({"seed_index": i, "player": r.player_name, "season": r.season,
                  "big5_share": g[g.receiver.isin(BIG5)].amount.sum() / g.amount.sum(),
                  "big5_share_steps12": g12[g12.receiver.isin(BIG5)].amount.sum() / g12.amount.sum()})
elite = pd.DataFrame(elite)
ne = elite.loc[elite.seed_index.eq(seed.name)].iloc[0]
elite = elite.loc[elite.seed_index.ne(seed.name)]
elite_sum = pd.Series({"neymar_big5_share": ne.big5_share, "neymar_big5_share_steps12": ne.big5_share_steps12,
                       "baseline_median": elite.big5_share.median(), "baseline_q25": elite.big5_share.quantile(0.25),
                       "baseline_q75": elite.big5_share.quantile(0.75), "neymar_percentile": (elite.big5_share < ne.big5_share).mean(),
                       "n_sales": len(elite)})
elite_sum.to_csv(style.TAB / "cascade_elite_share.csv")
elite_sum.round(3)

# %% [markdown]
# ## A2. Did fee inflation spread outward from PSG and Barcelona?
# Outcome: the **premium**, log(fee ÷ Transfermarkt market value at the time of transfer), of every
# paid transfer with a known market value. Treatment intensity: the buying club's hop distance from
# {PSG, Barcelona} in the *pre-shock* paid network (15/16–16/17, undirected).

# %%
players = load_raw()["players"][["player_id", "date_of_birth", "position"]]
pre_g = undirected_simple(build_graph(df, [2015, 2016], "paid", clubs))

def distances(g, sources):
    d = {}
    for s in sources:
        if s in g:
            for n, l in nx.single_source_shortest_path_length(g, s).items():
                d[n] = min(d.get(n, 99), l)
    return d

def band(x):
    return "0-1" if x <= 1 else ("2" if x == 2 else "3+")

reg = paid[paid.season.between(2014, 2019) & (paid.mv > 0)].merge(players, on="player_id", how="left")
reg["age"] = (reg.date - pd.to_datetime(reg.date_of_birth, errors="coerce")).dt.days / 365.25
reg["log_premium"] = np.log(reg.fee / reg.mv)
reg["buyer_league"] = reg.dst.map(lambda c: league.get(c, "untracked"))
reg["position"] = reg.position.fillna("Missing")
reg = reg[reg.age.between(15, 42)]

def did_data(sources, seasons_pre=(2015, 2016), seasons_post=(2017, 2018),
             exclude_focal=False, observed_buyers_only=False):
    dist = distances(pre_g, sources)
    d = reg[reg.season.isin(seasons_pre + seasons_post)].copy()
    if exclude_focal:
        focal = (d.player_id.eq(seed.player_id) & d.date.eq(seed.date)
                 & d.src.eq(seed.src) & d.dst.eq(seed.dst))
        d = d.loc[~focal].copy()
    if observed_buyers_only:
        d = d.loc[d.dst.isin(pre_g)].copy()
    d["dist"] = d.dst.map(lambda c: dist.get(c, 99))
    d["band"] = pd.Categorical(d.dist.map(band), ["3+", "2", "0-1"])
    d["post"] = d.season.isin(seasons_post).astype(int)
    d["near_post"] = ((d.band == "0-1") & (d.post == 1)).astype(int)  # <= 1 step from the seeds, after
    d["mid_post"] = ((d.band == "2") & (d.post == 1)).astype(int)     # 2 steps, after
    return d

# The post main effect is absorbed by the season fixed effects, so only band and band x post enter.
CONTROLS = "age + I(age**2) + C(position) + C(buyer_league) + C(season)"

def did(sources, outcome="log_premium", **kw):
    d = did_data(sources, **kw)
    d["log_fee"] = np.log(d.fee)
    m = smf.ols(f"{outcome} ~ C(band) + near_post + mid_post + {CONTROLS}", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.dst})
    return m, d

m, d = did([PSG, BAR])
band_med = d.groupby(["band", "post"]).log_premium.agg(["size", "median"]).unstack()
band_med.columns = [f"{a}_{'post' if b else 'pre'}" for a, b in band_med.columns]
band_med.to_csv(style.TAB / "neymar_band_medians.csv")
print(band_med.round(3))
def did_table(m, label):
    coef = m.params[["near_post", "mid_post"]]; ci = m.conf_int().loc[coef.index]
    return pd.DataFrame({"outcome": label, "coef": coef, "ci_low": ci[0], "ci_high": ci[1],
                         "p": m.pvalues[coef.index]})

m_fee, _ = did([PSG, BAR], outcome="log_fee")
did_tab = pd.concat([did_table(m, "log premium (fee / market value)"), did_table(m_fee, "log fee")])
did_tab.to_csv(style.TAB / "neymar_did.csv")
did_tab.round(3)

# %%
# Intersection-union test for the ordered alternative: both contrasts must be positive.
def ordered_pvalue(model):
    one_sided = []
    for contrast in ("near_post - mid_post = 0", "mid_post = 0"):
        result = model.t_test(contrast)
        p_two = float(np.asarray(result.pvalue).item())
        estimate = float(np.asarray(result.effect).item())
        one_sided.append(p_two / 2 if estimate > 0 else 1 - p_two / 2)
    return max(one_sided)

sensitivity = []
for sample, kwargs in [
    ("baseline", {}),
    ("exclude Neymar transfer", {"exclude_focal": True}),
    ("buyers in pre-event graph", {"observed_buyers_only": True}),
    ("both restrictions", {"exclude_focal": True, "observed_buyers_only": True}),
]:
    for outcome in ("log_premium", "log_fee"):
        model, sample_data = did([PSG, BAR], outcome=outcome, **kwargs)
        estimates = did_table(model, outcome).rename_axis("term").reset_index()
        sensitivity.append(estimates.assign(
            sample=sample, n=len(sample_data), buyers=sample_data.dst.nunique(),
            ordered_p=ordered_pvalue(model),
        ))
pd.concat(sensitivity, ignore_index=True).to_csv(style.TAB / "neymar_did_sensitivity.csv", index=False)

# %% [markdown]
# ### Event study: band × season coefficients (reference season 16/17, reference band 3+)

# %%
es = reg[reg.season.between(2014, 2019)].copy()
dist0 = distances(pre_g, [PSG, BAR])
es["near"] = (es.dst.map(lambda c: dist0.get(c, 99)) <= 1).astype(int)
es["mid"] = (es.dst.map(lambda c: dist0.get(c, 99)) == 2).astype(int)
terms = []
for s in [2014, 2015, 2017, 2018, 2019]:
    es[f"near_{s}"] = es.near * (es.season == s); es[f"mid_{s}"] = es.mid * (es.season == s)
    terms += [f"near_{s}", f"mid_{s}"]
f_es = "log_premium ~ near + mid + " + " + ".join(terms) + " + age + I(age**2) + C(position) + C(buyer_league) + C(season)"
m_es = smf.ols(f_es, data=es).fit(cov_type="cluster", cov_kwds={"groups": es.dst})
ev = []
for s in [2014, 2015, 2016, 2017, 2018, 2019]:
    for b in ["near", "mid"]:
        k = f"{b}_{s}"
        if s == 2016:
            ev.append((s, b, 0, 0, 0))
        else:
            lo, hi = m_es.conf_int().loc[k]
            ev.append((s, b, m_es.params[k], lo, hi))
ev = pd.DataFrame(ev, columns=["season", "band", "coef", "lo", "hi"])
ev.to_csv(style.TAB / "neymar_event_study.csv", index=False)

# Did the bands already move apart before the transfer? A joint test of the seasons before it, the average rise per
# season, and the main regression without the part of 2017/18 that came before the transfer.
d_late = d[~((d.season == 2017) & (d.date < seed.date))]
m_late = smf.ols(f"log_premium ~ C(band) + near_post + mid_post + {CONTROLS}", data=d_late).fit(
    cov_type="cluster", cov_kwds={"groups": d_late.dst})
pre_test = pd.DataFrame([{
    "near_pre_p": float(m_es.wald_test("near_2014 = 0, near_2015 = 0", scalar=True).pvalue),
    "mid_pre_p": float(m_es.wald_test("mid_2014 = 0, mid_2015 = 0", scalar=True).pvalue),
    "near_rise_per_season": -m_es.params["near_2014"] / 2, "near_rise_p": m_es.pvalues["near_2014"],
    "near_late": m_late.params["near_post"], "near_late_lo": m_late.conf_int().loc["near_post", 0],
    "near_late_hi": m_late.conf_int().loc["near_post", 1], "n_late": len(d_late),
    "share_before": 1 - (len(d_late) - (d.season != 2017).sum()) / (d.season == 2017).sum()}])
pre_test.to_csv(style.TAB / "neymar_pretrend.csv", index=False)
pre_test.round(3)

# %%

fig, ax = plt.subplots(figsize=(2.55, 2.3))
ax.axvspan(2016.5, 2019.6, color=style.GRID, alpha=0.55, lw=0, zorder=0)
ax.text(2016, -0.06, "reference\nseason", ha="center", va="top", fontsize=8, color=style.INK2)
for b, c, mk, off, lab in [("near", style.SEQ[5], "o", -0.12, "≤ 1 step from PSG/Barça"),
                           ("mid", style.SEQ[3], "s", 0.12, "2 steps away")]:
    e = ev[ev.band == b]
    ax.errorbar(e.season + off, e.coef, yerr=[e.coef - e.lo, e.hi - e.coef], color=c, marker=mk, ms=3.5,
                capsize=2, lw=0, elinewidth=1.1, label=lab, zorder=3)
    ax.plot(e.season + off, e.coef, color=c, lw=0.9, alpha=0.6, zorder=2)
ax.axhline(0, color=style.INK2, lw=0.8, zorder=1)
ax.set_xticks(range(2014, 2020))
ax.set_xticklabels([f"{y % 100:02d}/{(y + 1) % 100:02d}" for y in range(2014, 2020)], fontsize=8, rotation=45, ha="right", rotation_mode="anchor")
ax.tick_params(axis="y", labelsize=8)
ax.set_xlim(2013.6, 2019.6)
ax.set_ylabel("Extra premium vs buyers\n3+ steps away (log points)", fontsize=8.5)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False, fontsize=8.5, handletextpad=0.3)
style.save(fig, "fig_neymar_event_study")
Image(str(style.FIG / "fig_neymar_event_study.png"))

# %% [markdown]
# ### Placebo: the same DiD with random pairs of other elite clubs as the "shock" seeds
# If any elite pair produces a similar near-band effect, the result reflects general inflation in the
# elite core rather than something specific to the Neymar transfer.

# %%
pre_s = pd.Series(dict(pre_g.degree(weight="weight")))
elite = [c for c in pre_s.nlargest(32).index if c not in (PSG, BAR)]
rng = np.random.default_rng(42)
KEY = "near_post"
obs = m.params[KEY]
plac = []
for i in range(200):
    pair = list(rng.choice(elite, 2, replace=False))
    mp, _ = did(pair)
    plac.append(mp.params.get(KEY, np.nan))
plac = np.array(plac)
p_emp = (np.sum(plac >= obs) + 1) / (np.sum(~np.isnan(plac)) + 1)
pd.Series(plac).to_csv(style.TAB / "neymar_placebo_coefs.csv", index=False)
print(f"observed near×post = {obs:.3f}; placebo mean {np.nanmean(plac):.3f}, sd {np.nanstd(plac):.3f}; empirical p = {p_emp:.3f}")
pd.Series({"cascade_clubs": ney_sum["clubs_reached"], "cascade_leagues": ney_sum["leagues_reached"],
           "cascade_multiplier": ney_sum["multiplier"], "cascade_recirculated_m": ney_sum["recirculated"] / 1e6,
           "cascade_clubs_under_1m": int((ney[ney.hop > 0].groupby("receiver").amount.sum() < 1e6).sum()),
           "cascade_depth": ney_sum["depth"], "baseline_n": len(other),
           "resid_pct_clubs": pct_c, "resid_pct_money": pct_m,
           "baseline_fee_elasticity": fit.params["np.log(seed_fee)"],
           "did_obs": obs, "placebo_mean": np.nanmean(plac), "placebo_sd": np.nanstd(plac), "placebo_p": p_emp,
           "n_did": len(d)}).to_csv(style.TAB / "neymar_summary.csv")

# %% [markdown]
# ## A3. Did the elite core change?

# %%
GP = season_graphs(df, "paid", clubs)
rows = []
for s, g in GP.items():
    u = undirected_simple(g)
    rc20 = rich_club_top(u, 20); rc50 = rich_club_top(u, 50)
    nulls20, nulls50, wnull = [], [], []
    for i in range(50):
        h = rewire_undirected(u, seed=i)
        nulls20.append(rich_club_top(h, 20)); nulls50.append(rich_club_top(h, 50))
        wnull.append(weighted_rich_club_top(shuffle_weights(u, seed=i), 20))
    core = nx.core_number(u); kmax = max(core.values())
    rows.append({"season": s, "rc20": rc20, "rc20_norm": rc20 / np.mean(nulls20),
                 "rc50": rc50, "rc50_norm": rc50 / np.mean(nulls50),
                 "wrc20": weighted_rich_club_top(u, 20),
                 "wrc20_norm": weighted_rich_club_top(u, 20) / np.mean(wnull),
                 "kmax": kmax, "core_size": sum(v == kmax for v in core.values()),
                 "core": {n for n, v in core.items() if v == kmax},
                 **strength_concentration(g, 20)})
core_df = pd.DataFrame(rows)
core_df["core_jaccard_prev"] = [np.nan] + [len(a & b) / len(a | b) for a, b in zip(core_df.core[1:], core_df.core[:-1])]
core_df.drop(columns="core").to_csv(style.TAB / "elite_core_by_season.csv", index=False)
core_df.drop(columns="core").assign(season=core_df.season.map(season_label)).set_index("season").round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.4), sharex=True)
panels = [("rc20_norm", "Rich-club, top 20 (vs null)", style.BLUE),
          ("wrc20_norm", "Weighted rich-club, top 20 (vs null)", style.BLUE),
          ("gini_in", "Gini of spending (in-strength)", style.BLUE),
          ("top20_buyer_share", "Share of all fees spent by top-20 buyers", style.BLUE)]
for ax, (k, t, c) in zip(axes.flat, panels):
    ax.plot(core_df.season, core_df[k], color=c, marker="o", ms=3)
    if "norm" in k: ax.axhline(1, color=style.INK2, lw=0.8)
    style.event_lines(ax, labels=False); ax.set_title(t, fontsize=10)
for ax in axes[1]:
    ax.set_xticks([2014, 2017, 2020, 2023]); ax.set_xticklabels(["14/15", "17/18", "20/21", "23/24"])
fig.text(0.5, -0.01, "Dashed grey lines: Neymar (17/18) and Ronaldo (22/23) · Normalised values > 1 mean the top clubs trade with each other more than chance",
         ha="center", fontsize=8.5, color=style.INK2)
fig.tight_layout()
style.save(fig, "fig_elite_core")
Image(str(style.FIG / "fig_elite_core.png"))
