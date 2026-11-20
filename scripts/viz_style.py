"""Shared chart style for EDA figures (reference palette from the dataviz guide, light mode)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STATE_COLOR = {"CA": SERIES[0], "FL": SERIES[1], "TX": SERIES[2]}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV_LO, DIV_MID, DIV_HI = "#e34948", "#f0efec", "#2a78d6"   # below / at / above chain average
OTHER = "#b5b3ab"

plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


def source(fig, text="Source: comp stores (227 stores, weeks 2025-02-03 to 2026-10-05)"):
    fig.text(0.01, -0.02, text, color=MUTED, fontsize=8, ha="left", va="top")


def fig_title(fig, text, sub=None):
    """Figure-level title + subtitle placed above the axes (bbox='tight' keeps them in frame)."""
    fig.text(0.01, 1.07 if sub else 1.02, text, fontsize=13, fontweight="bold", color=INK, ha="left", va="bottom")
    if sub:
        fig.text(0.01, 1.02, sub, fontsize=9, color=INK2, ha="left", va="bottom")
