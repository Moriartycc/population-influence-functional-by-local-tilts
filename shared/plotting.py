"""Publication plot settings shared with the dimension-free numerical experiments."""
from matplotlib import rcParams


PAPER_WIDTH = 7.2
ORANGE, PURPLE, GREEN, BLUE = "#be5d24", "#8c68a8", "#388d80", "#186a9c"


def use_paper_style():
    rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.13, linewidth=.6)
    ax.tick_params(length=3, pad=2)
