"""Render four half-width vector panels from the validated CIFAR-10 run."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.plotting import BLUE, GREEN, ORANGE, PAPER_WIDTH, style_axes, use_paper_style


def panel():
    fig, ax = plt.subplots(figsize=(PAPER_WIDTH/2, 2.62))
    style_axes(ax)
    fig.subplots_adjust(left=.21, right=.963, top=.96, bottom=.24)
    return fig, ax


def classes(table, output):
    fig, ax = panel()
    offsets = {"plane":(0,-11), "car":(3,4), "bird":(4,3), "cat":(-5,-8),
               "deer":(-5,2), "dog":(5,-2), "frog":(4,0), "horse":(3,3),
               "ship":(-5,2), "truck":(4,3)}
    win = set(table["class"][[table["angular"].argmax(), table["radial"].argmax()]])
    for row in table:
        name, a, r = row["class"], row["angular"], row["radial"]
        color = ORANGE if name in win else BLUE
        ax.scatter(a, r, s=23 if name in win else 14, marker="D" if name in win else "o",
                   color=color, edgecolors="white", linewidths=.45, zorder=3)
        dx, dy = offsets[name]
        ax.annotate(name, (a,r), xytext=(dx,dy), textcoords="offset points", fontsize=8.8,
                    ha="right" if dx<0 else "left", va="bottom" if dy>=0 else "center", color=color)
    ax.set(xlabel="Angular sensitivity", ylabel="Radial sensitivity", xlim=(.08,.56), ylim=(.115,.25),
           xticks=[.1,.2,.3,.4,.5], yticks=[.12,.16,.20,.24])
    fig.savefig(output / "class-effects.pdf")
    plt.close(fig)


def refits(data, name, winner, output):
    fig, ax = panel()
    fig.subplots_adjust(bottom=.35)
    rows = data[data["class"] == winner]
    ax.plot(rows["t"], rows[name+"_predicted"], color=ORANGE, ls="--", lw=1.25, label="First-order prediction")
    ax.plot(rows["t"], rows[name+"_actual"], color=BLUE, marker="o", mfc="white", mew=.9,
            ms=3.7, lw=1.05, label="Weighted refit")
    ax.set(xlabel=f"{winner.capitalize()} tilt strength $t$",
           ylabel="Angular error" if name=="angular" else "Radial error",
           xticks=[0,.05,.10,.15,.20], xlim=(-.005,.205))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.52, .0),
               ncol=2, handlelength=1.45, columnspacing=.9)
    fig.savefig(output / f"class-{name}-refits.pdf")
    plt.close(fig)


def joint(root, output):
    summary = json.loads((root / "bootstrap-summary.json").read_text())
    cloud = np.genfromtxt(root / "bootstrap-maxima.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    fig, ax = panel()
    fig.subplots_adjust(bottom=.33, left=.18)
    ax.scatter(cloud["angular"], cloud["radial"], s=5.8, lw=0, color=BLUE, alpha=.32)
    ax.add_patch(Circle(summary["center"], summary["radius"], fc="none", ec=BLUE, lw=1.25, zorder=3))
    estimate = ax.scatter(*summary["center"], marker="x", lw=1.25, color=ORANGE, s=29, zorder=4)
    ax.set(xlabel="Maximal angular sensitivity", ylabel="Maximal radial sensitivity", aspect="equal")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.legend([estimate, Line2D([],[],color=BLUE,lw=1.25)], ["Estimate","90% set"],
               loc="lower center", bbox_to_anchor=(.55, .0), ncol=2, columnspacing=1.4)
    fig.savefig(output / "class-bootstrap-region.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_paper_style()
    def read(name):
        return np.genfromtxt(args.root / name, delimiter=",", names=True, dtype=None, encoding="utf-8")
    points = read("class-effects.csv")
    fits = read("weighted-refits.csv")
    classes(points, args.output)
    for coordinate in ("angular", "radial"):
        win = points["class"][points[coordinate].argmax()]
        refits(fits, coordinate, win, args.output)
    if not args.baseline_only:
        joint(args.root, args.output)
