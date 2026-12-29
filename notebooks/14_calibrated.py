# %% [markdown]
# # 14 · Calibrated permutation test of the step changes
# Notebooks 04 and 05 rank each metric's step change Δ(t) (Eq. 3) against the nine candidate dates and
# keep the changes that are large (≥ 5%), rank first or second, and stay so under coverage controls.
# That filter is not a calibrated test. Here every step gets a permutation p-value under two null
# models, each reordering the twelve seasons with one order shared by all 13 metrics. Every distinct
# assignment is listed (495 and 2,970), so there is no simulation error (src/steptest.py):
#
# * **changes**: the season-to-season changes are exchangeable (a random walk with drift);
# * **levels**: the deviations from a linear trend are exchangeable (a stationary series around a trend).
#
# We report the larger of the two p-values, so the result holds under either null, and correct for the
# 26 event tests (13 metrics × 2 events) with Benjamini–Hochberg, and with Holm as a check: the metrics are
# correlated, and Holm holds under any dependence between tests. A joint statistic, the sum of
# standardised |Δ| over a set of metrics, asks whether a date moves the money or topology metrics as a
# whole more than a random date. With 12 seasons there are only 11 season-to-season changes, so a change
# made in a single season cannot reach a small p under the first null: the test has little power, and a
# non-significant step is not evidence of no change.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import numpy as np, pandas as pd
import style
from panel import MONEY, TOPO
from steptest import bh, calibrated, holm

panel = pd.read_csv(style.TAB / "shock_metric_panel.csv", index_col=0)
panel = panel[MONEY + TOPO]
DATES = list(range(2016, 2025))
EVENTS = {"Neymar": 2017, "Ronaldo": 2023}

p_chg, p_lev, p, joint = calibrated(panel, DATES, {"money": MONEY, "topology": TOPO, "all": MONEY + TOPO})

# %% [markdown]
# ## 1. The 26 event tests

# %%
rows = []
for ev, t in EVENTS.items():
    for m in MONEY + TOPO:
        rows.append({"event": ev, "metric": m, "kind": "money" if m in MONEY else "topology",
                     "p_changes": p_chg.loc[t, m], "p_levels": p_lev.loc[t, m], "p": p.loc[t, m]})
ev = pd.DataFrame(rows)
ev["q"] = bh(ev.p)
ev["holm"] = holm(ev.p)
ev.to_csv(style.TAB / "calibrated_steps.csv", index=False)
ev.sort_values("p").round(3)

# %% [markdown]
# ## 2. Joint tests per date, and the smallest p at any date

# %%
joint.index.name = "date"
joint.to_csv(style.TAB / "calibrated_joint.csv")
p.to_csv(style.TAB / "calibrated_p_all_dates.csv")
joint.round(3)

# %%
# The changes the robustness filter keeps (notebook 05), with their calibrated p-values
sig = pd.read_csv(style.TAB / "significance_check.csv")
sig = sig.merge(ev[["event", "metric", "p", "q"]], on=["event", "metric"], how="left")
sig.to_csv(style.TAB / "significance_calibrated.csv", index=False)
sig.round(3)

# %% [markdown]
# **Reading.** No step at either event survives the correction for 26 tests. The changes the robustness
# filter keeps have p of about 0.1 or more,
# so we call them *robust* (large, ranked first or second, and stable under coverage controls) rather
# than *significant*. Neither event date moves the money or the topology metrics as a whole more than a
# random date does.
