"""Shared figure style for the report (white background, A4 text width).

Each club group has the same colour in every figure: Big-5 = blue, Saudi = orange, other
tracked = aqua, untracked = dark grey, background = light grey. The four group colours stay distinct
for colour-blind readers. Aqua has less than 3:1 contrast against white, so anything drawn in aqua is labelled
directly or in a legend.
"""
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
TAB = ROOT / "tables"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, INK2, GRID = "#9a9993", "#0b0b0b", "#52514e", "#e6e5e0"
DGREY = "#6b6a65"  # grey as a category: GREY and AQUA look alike to deuteranopes, DGREY and AQUA do not
GROUP_COLORS = {"Big-5": BLUE, "Saudi": ORANGE, "Other tracked": AQUA, "Untracked": DGREY}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

TEXT_WIDTH = 6.3  # inches, A4 with 2.5 cm margins


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],  # ships with matplotlib
        "font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 5,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def event_lines(ax, x_neymar=2017, x_ronaldo=2022.5, labels=True, y=0.97, color=GREY, lw=1, zorder=0):
    """Grey dashed markers for the two shocks on a season-start-year axis.

    Neymar (Aug 2017) opens season 17/18 -> 2017; Ronaldo (Jan 2023) is mid-season 22/23 -> 2022.5.
    """
    for x, lab in [(x_neymar, "Neymar\n(Aug 2017)"), (x_ronaldo, "Ronaldo\n(Jan 2023)")]:
        ax.axvline(x, color=color, lw=lw, ls="--", zorder=zorder)
        if labels:
            ax.text(x, y, " " + lab, transform=ax.get_xaxis_transform(), va="top", ha="left",
                    fontsize=8.5, color=INK2)


def season_ticks(ax, seasons):
    ax.set_xticks(seasons)
    ax.set_xticklabels([f"{s % 100:02d}/{(s + 1) % 100:02d}" for s in seasons], rotation=45, ha="right")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp -> byte-identical re-runs
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
