"""Build the three manuscript panels from a completed age-interval run."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.plotting import BLUE, GREEN, ORANGE, PAPER_WIDTH, style_axes, use_paper_style


COLORS = {"angular": ORANGE, "radial": GREEN}
MARKERS = {"angular": "D", "radial": "s"}


def age_label(winner):
    return f"Ages {winner['age_min']} to {winner['age_max']}"


def intervals(data, summary, output):
    fig, ax = plt.subplots(figsize=(PAPER_WIDTH / 2, 2.72))
    fig.subplots_adjust(left=.20, right=.965, bottom=.22, top=.955)
    style_axes(ax)
    ax.scatter(data["angular"], data["radial"], s=7, alpha=.38, color=BLUE,
               linewidths=0, rasterized=True)
    for key, winner in summary["maximizers"].items():
        xy = (winner["angular"], winner["radial"])
        ax.scatter(*xy, marker=MARKERS[key], color=COLORS[key], edgecolors="white",
                   linewidths=.5, s=32, zorder=3)
        label_at = (.148, .046) if key == "angular" else (.106, .119)
        ax.annotate(age_label(winner), xy, xytext=label_at, ha="right", va="center",
                    fontsize=9, color=COLORS[key], bbox=dict(facecolor="white", alpha=.88, edgecolor="none", pad=1),
                    arrowprops=dict(arrowstyle="-", color=COLORS[key], lw=.7, shrinkB=4))
    ax.set(xlabel="Angular sensitivity", ylabel="Radial sensitivity", xlim=(0, .15),
           ylim=(0, .128), xticks=[0, .05, .10, .15], yticks=[0, .03, .06, .09, .12])
    fig.savefig(output / "age-interval-effects.pdf", dpi=300)
    plt.close(fig)


def joint_region(draws, summary, output):
    fig, ax = plt.subplots(figsize=(PAPER_WIDTH / 2, 2.72))
    fig.subplots_adjust(left=.18, right=.97, bottom=.30, top=.97)
    style_axes(ax)
    center, radius = summary["center"], summary["radius"]
    ax.scatter(draws["angular"], draws["radial"], s=6, alpha=.35, color=BLUE,
               linewidths=0, rasterized=True)
    ball = Circle(center, radius, edgecolor=BLUE, facecolor="none", lw=1.35, zorder=3)
    ax.add_patch(ball)
    estimate = ax.scatter(*center, color=ORANGE, marker="x", linewidths=1.4, s=34, zorder=4)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Maximal angular sensitivity", ylabel="Maximal radial sensitivity")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.legend([estimate, Line2D([], [], color=BLUE, lw=1.35)], ["Estimate", "90% set"],
               loc="lower center", bbox_to_anchor=(.55, -.005), ncol=2, columnspacing=1.4)
    fig.savefig(output / "age-bootstrap-region.pdf", dpi=300)
    plt.close(fig)


def weighted_refits(data, summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 2.58), sharex=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.33, top=.96, wspace=.32)
    for key, ax, label in zip(("angular", "radial"), axes,
                              ("Angular error", "Radial error")):
        style_axes(ax)
        for winner, color in COLORS.items():
            rows = data[data["optimizer"] == winner]
            ax.plot(rows["t"], rows[key + "_predicted"], color=color, ls="--", lw=1.15)
            ax.plot(rows["t"], rows[key + "_actual"], color=color, lw=.9,
                    marker="o", ms=3.5, mfc="white", mew=.85)
        ax.set(xlabel="Tilt strength $t$", ylabel=label, xlim=(-.006, .206),
               xticks=[0, .05, .10, .15, .20])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    handles = [Line2D([], [], color=color, lw=2, label=age_label(summary["maximizers"][winner]))
               for winner, color in COLORS.items()]
    handles.extend([Line2D([], [], color=".2", lw=1.1, ls="--", label="First-order prediction"),
                    Line2D([], [], color=".2", lw=.9, marker="o", mfc="white", ms=3.5,
                           label="Weighted refit")])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .005),
               ncol=4, columnspacing=1.2, handlelength=1.6)
    fig.savefig(output / "age-weighted-refits.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_paper_style()
    summary = json.loads((args.run / "bootstrap-summary.json").read_text())
    for filename, plot in (("interval-effects", intervals), ("bootstrap-draws", joint_region),
                           ("weighted-refits", weighted_refits)):
        rows = np.genfromtxt(args.run / (filename + ".csv"), delimiter=",", names=True,
                             dtype=None, encoding="utf-8")
        plot(rows, summary, args.output)
