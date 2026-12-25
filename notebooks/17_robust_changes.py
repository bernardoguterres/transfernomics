# %% [markdown]
# # 17 · Total fees in euros and in logs
# **Does the unit matter?** The market grows, so equal percentage changes are larger in euros at later dates. Here
# the step test on total fees is repeated in euros and in logs. (Notebook 04 does the same for z-scores.)

# %%
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import display
import style

panels = pd.read_csv(style.TAB / "metric_panels.csv")
SEASONS = sorted(panels.season.unique())
DATES = [t for t in SEASONS if t - 2 in SEASONS and t + 1 in SEASONS]

# %% [markdown]
# ## Total fees in euros and in logs

# %%
rows = []
for net, d in panels.groupby("network"):
    fees = d.set_index("season").total_fees_bn
    before = {t: (fees[t - 2] + fees[t - 1]) / 2 for t in DATES}
    after = {t: (fees[t] + fees[t + 1]) / 2 for t in DATES}
    logs = np.log(fees)
    step_eur = pd.Series({t: after[t] - before[t] for t in DATES})
    step_log = pd.Series({t: (logs[t] + logs[t + 1] - logs[t - 2] - logs[t - 1]) / 2 for t in DATES})
    rank_eur, rank_log = (s.abs().rank(ascending=False).astype(int) for s in (step_eur, step_log))
    rows += [dict(network=net, date=t, step_eur_bn=step_eur[t], pct_change=after[t] / before[t] - 1,
                  step_log=step_log[t], rank_eur=rank_eur[t], rank_log=rank_log[t]) for t in DATES]
units = pd.DataFrame(rows).round(6)
units.to_csv(style.TAB / "fee_step_units.csv", index=False)
display(units[units.date.isin([2017, 2023])].round(3))

# %% [markdown]
# In euros the Saudi date ranks second on every set of clubs. In logs it ranks fourth, behind Neymar's date
# (third). In euros the rise in total fees would pass the robustness rule only because the market has grown, so the
# panel measures fees in logs (`src/panel.py`). The money result rests on the share spent outside the Big-5, which
# does not grow with the market. The two robust changes are drawn season by season in the report's Figure 4
# (notebook 15).
