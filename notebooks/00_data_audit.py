# %% [markdown]
# # 00 · Data audit
# What the raw Transfermarkt snapshot contains, what each cleaning rule removes, and the
# coverage bias that later analyses must control for.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import style; style.apply()
from clean import clean, CleanConfig, load_raw
from networks import load_clean, SEASONS, season_label

raw = load_raw()
df, clubs = load_clean()
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Cleaning audit: rows remaining after each rule

# %%
_, info = clean(raw=raw)
audit = pd.Series(info["audit"]).rename("rows")
audit.to_csv(style.TAB / "cleaning_audit.csv")
audit

# %% [markdown]
# ## 2. Sanity checks on the two focal transfers

# %%
ney = df[(df.player_name == "Neymar") & (df.season == 2017)]
ron = df[(df.player_name == "Cristiano Ronaldo") & (df.season == 2022)]
assert len(ney) == 1 and ney.fee.iloc[0] == 222e6 and ney.from_name.iloc[0] == "Barcelona" and ney.to_name.iloc[0] == "PSG"
assert len(ron) == 1 and ron.from_name.iloc[0] == "Man Utd" and ron.to_name.iloc[0] == "Al-Nassr" and ron.bridged.iloc[0]
assert not df.from_name.isin({"Without Club", "Unknown", "Retired"}).any()
assert df.date.max() <= pd.Timestamp("2026-07-06")
pd.concat([ney, ron])[["date", "player_name", "from_name", "to_name", "fee", "bridged"]]

# %% [markdown]
# ## 3. Loan detection spot check (30 random detected loans)

# %%
dl, _ = clean(CleanConfig(drop_loans=False), raw=raw)
spot = dl[dl.is_loan & dl.season.between(2014, 2025)].sample(30, random_state=7)
spot[["date", "player_name", "from_name", "to_name", "fee"]]

# %% [markdown]
# Return legs are almost all dated 30 June (end of season), as expected for loans.

# %%
ret = dl[dl.loan_leg == "return"]
ret_share = ret.date.dt.strftime("%m-%d").isin(["06-30", "12-31", "01-01", "07-01"]).mean()
print(f"detected loan return legs dated on a season boundary (30 Jun/1 Jul/31 Dec/1 Jan): {ret_share:.1%}")
print(f"paid transfers flagged as loan: {(dl.paid & dl.is_loan).sum()} of {dl.paid.sum()}")

# %% [markdown]
# ## 4. Coverage over time
# The dataset is built from players who appear in tracked leagues, so earlier seasons are
# under-sampled. We compare (a) all cleaned moves, (b) paid moves, (c) moves where both
# clubs are among the 796 tracked clubs.

# %%
tracked = set(clubs.club_id)
d = df[df.season.isin(SEASONS)]
cov = pd.DataFrame({
    "all moves": d.groupby("season").size(),
    "paid moves": d[d.paid].groupby("season").size(),
    "both clubs tracked": d[d.src.isin(tracked) & d.dst.isin(tracked)].groupby("season").size(),
    "fees (EUR bn)": d[d.paid].groupby("season").fee.sum() / 1e9,
})
cov.index = [season_label(s) for s in cov.index]
cov.to_csv(style.TAB / "coverage_by_season.csv")
cov.round(2)

# %%
fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 3.0))
idx = cov.copy(); idx.index = SEASONS
for col, c in [("all moves", style.GREY), ("both clubs tracked", style.AQUA), ("paid moves", style.BLUE)]:
    y = idx[col] / idx[col].iloc[0] * 100
    ax.plot(SEASONS, y, color=c, marker="o")
    ax.text(SEASONS[-1] + 0.2, y.iloc[-1], col, color=style.INK2, va="center", fontsize=9)
ax.axhline(100, color=style.INK2, lw=0.8)
style.event_lines(ax)
style.season_ticks(ax, SEASONS)
ax.set_ylabel("Transfers per season\n(index, 14/15 = 100)")
ax.set_xlim(2013.6, 2027.6)
style.save(fig, "fig_coverage")
from IPython.display import Image; Image(str(style.FIG / "fig_coverage.png"))
