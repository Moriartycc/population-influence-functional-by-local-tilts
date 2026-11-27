"""Build the four panels of the Section 7.1 figure from a completed rerun."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np
from asymmetric_design import KAPPA, population_mean, population_values


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from shared.plotting import BLUE, GREEN, ORANGE, PAPER_WIDTH, PURPLE, style_axes, use_paper_style

PANEL_WIDTH = PAPER_WIDTH / 2


def plot_population(kappa, output):
    x = np.unique(np.append(np.linspace(-kappa, 1, 401), 0))
    gamma = np.linspace(0, 1, 401)
    fig_a, design = plt.subplots(figsize=(PANEL_WIDTH, 2.15))
    fig_b, extrema = plt.subplots(figsize=(PANEL_WIDTH, 2.15))
    density = 2 * np.abs(x) / (1 + kappa**2)
    design.plot(x, density, color=BLUE, lw=1.35, label=r"$p(x)$")
    design.plot(x, x*x, color=ORANGE, lw=1.35, label=r"$y=x^2$")
    mean = population_mean(kappa)
    design.axhline(mean, color=".35", ls=":", lw=1.15,
                   label=rf"$\theta_0={mean:.3f}$")
    design.set(xlabel=r"$x$", xlim=(-kappa, 1), ylim=(-.015, 1.09),
               yticks=[0, .25, .5, .75, 1], xticks=[-kappa, -.5, 0, .5, 1])
    one, two = population_values(gamma, kappa)
    extrema.plot(gamma, one, color=BLUE, lw=1.35, label="One interval")
    extrema.plot(gamma, two, color=ORANGE, lw=1.35, label="Two intervals")
    extrema.set(xlabel=r"Mass budget $\gamma$", ylabel="Maximal influence",
                xlim=(0, 1), ylim=(0, .135), xticks=[0, .25, .5, .75, 1],
                yticks=[0, .04, .08, .12])
    for fig, ax, filename in ((fig_a, design, "mean-design.pdf"),
                              (fig_b, extrema, "mean-extrema.pdf")):
        fig.subplots_adjust(left=.18, right=.95, bottom=.34, top=.97)
        style_axes(ax)
        ax.xaxis.labelpad = 2
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center",
                   bbox_to_anchor=(.535, .002), ncol=len(labels),
                   handlelength=1.45, columnspacing=.85)
        fig.savefig(output / filename)
        plt.close(fig)


def plot_bootstrap_set(cloud, kappa, output):
    assert len(cloud) == 2500
    fig, ax = plt.subplots(figsize=(PANEL_WIDTH, 2.9))
    fig.subplots_adjust(left=.19, right=.96, bottom=.245, top=.97)
    theta = np.array([cloud["empirical_estimate_one"][0], cloud["empirical_estimate_two"][0]])
    reps = np.column_stack((cloud["empirical_bootstrap_one"], cloud["empirical_bootstrap_two"]))
    radius = np.quantile(np.linalg.norm(reps-theta, axis=1), .90)
    style_axes(ax)
    ax.add_patch(Circle(theta, radius, ec=BLUE, fc="none", lw=1.35, zorder=3))
    ax.scatter(*reps.T, s=3, color=BLUE, alpha=.24, rasterized=True, linewidths=0)
    ax.scatter(*theta, color=".15", s=24, marker="x", label="Estimate", zorder=4)
    ax.scatter(*population_values(.15, kappa), color=ORANGE, s=48, marker="*", label="Population", zorder=4)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="One-interval maximum", ylabel="Two-interval maximum")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.labelpad = 2
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(.54, .002), columnspacing=1)
    fig.savefig(output / "mean-joint-set.pdf", dpi=260)
    plt.close(fig)


def plot_coverage(data, output):
    sizes = np.unique(data["n"]).astype(int)
    assert sizes.tolist() == [500, 1000, 1500, 2500]
    fig, axes = plt.subplots(2, 2, figsize=(PANEL_WIDTH, 2.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.184, right=.963, bottom=.18, top=.895, wspace=.17, hspace=.44)
    coverage = data["empirical_hits"] / data["trials"]
    lower = min(.80, np.floor((np.min(coverage)-.02)*20)/20)
    upper = min(1.0, max(.95, np.ceil((np.max(coverage)+.02)*20)/20))
    tick_step = .10 if upper - lower > .21 else .05
    ticks = np.arange(np.ceil((lower-1e-10)/tick_step)*tick_step, upper+.001, tick_step)
    for i, (n, panel) in enumerate(zip(sizes, axes.flat)):
        style_axes(panel)
        subset = data[data["n"] == n]
        assert len(subset) == 20 and np.all(subset["resamples"] == n)
        panel.axhline(.90, color=".3", ls="--", lw=.9)
        panel.plot(subset["gamma"], subset["empirical_hits"]/subset["trials"],
                   lw=1.15, marker="o", ms=2.5, mfc="white", mew=.65,
                   color=(ORANGE, PURPLE, GREEN, BLUE)[i])
        panel.set(xlim=(0, 1), ylim=(lower, upper), xticks=[0, .5, 1],
                  yticks=np.round(ticks, 2))
        panel.set_title(f"$n={n:,}$".replace(",", r"{,}"), fontsize=10, pad=3)
    fig.text(.57, .025, r"Mass budget $\gamma$", ha="center", va="bottom")
    fig.text(.008, .535, "Coverage", rotation=90, ha="left", va="center")
    fig.savefig(output / "mean-coverage.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.genfromtxt(args.results / "coverage.csv", delimiter=",", names=True)
    assert len(data) == 80 and np.all(data["trials"] == 10000) and np.allclose(data["kappa"], KAPPA)
    cloud = np.genfromtxt(args.results / "empirical-bootstrap-example.csv", delimiter=",", names=True)
    use_paper_style()
    plot_population(KAPPA, args.output)
    plot_bootstrap_set(cloud, KAPPA, args.output)
    plot_coverage(data, args.output)
