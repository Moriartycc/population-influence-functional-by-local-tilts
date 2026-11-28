"""Draw the schematic of case deletion and a population age tilt in Section 1.1."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.plotting import BLUE, ORANGE, use_paper_style


def draw(output):
    use_paper_style()
    fig = plt.figure(figsize=(7.2, 2.5))
    sample = fig.add_axes([.065, .42, .395, .448])
    population = fig.add_axes([.58, .42, .395, .448])
    ink, muted = "#343b40", "#637078"
    fig.add_artist(Line2D([.505, .505], [.07, .97], transform=fig.transFigure,
                          color="#cdd0d2", lw=.65))
    for ax in (sample, population):
        ax.set_xlim(18, 82)
        ax.set_xticks([20, 35, 50, 65, 80])
        ax.set_xlabel("Age (years)", labelpad=2)
        ax.tick_params(length=2.5, color=muted, pad=2.4)
        ax.spines["bottom"].set_bounds(20, 80)
        ax.spines[["bottom", "left"]].set_color(muted)
        ax.spines[["bottom", "left"]].set_linewidth(.65)
        ax.spines[["top", "right"]].set_visible(False)

    # One dot per participant in five-year age bins. The marked cases are illustrative.
    counts = [1, 2, 3, 5, 7, 9, 7, 8, 5, 4, 2, 1]
    centers = np.arange(22.5, 80, 5)
    marked_ages = [52.5, 62.5, 72.5]
    ages = np.repeat(centers, counts)
    levels = np.concatenate([np.arange(1, count + 1) for count in counts])
    omit = np.isin(ages, marked_ages) & (levels == np.repeat(counts, counts))
    sample.scatter(ages[~omit], levels[~omit], s=34, color=ink, linewidths=0)
    sample.scatter(ages[omit], levels[omit], s=34, marker="x", color=ORANGE,
                   linewidths=1.45, label=r"Removal of subset $S$")
    sample.set_ylim(0, 9.8)
    sample.set_yticks([0, 3, 6, 9])
    sample.set_ylabel("Participants", labelpad=3)
    sample.spines["left"].set_bounds(0, 9)
    sample.legend(loc="lower center", bbox_to_anchor=(.5, 1.015),
                  handlelength=1.2, handletextpad=.45, borderaxespad=0)

    # P(age > 50) = 1/2 for this symmetric age distribution.
    law = beta(3, 3, loc=20, scale=60)
    threshold = 50
    group_mass = law.sf(threshold)
    population.set_ylim(0, .043)
    population.set_yticks([0, .02, .04], labels=["0", ".02", ".04"])
    population.set_ylabel("Density", labelpad=2)
    population.spines["left"].set_bounds(0, .04)
    population.axvline(threshold, ymin=0, ymax=.94, color="#aeb7bb",
                       lw=.65, ls=(0, (1.4, 2)), zorder=0)
    # For h(age) = 1{age > 50}, dP_h/dP = (1 + h) / (1 + P h).
    for lo, hi, weight in [(20, threshold, 1), (threshold, 80, 2)]:
        x = np.linspace(lo, hi, 251)
        density = law.pdf(x)
        tilted = density * weight / (1 + group_mass)
        fill_color = BLUE if lo == threshold else muted
        population.fill_between(x, density, tilted, color=fill_color, alpha=.15, linewidth=0)
        population.plot(x, tilted, color=BLUE, lw=1.6, solid_capstyle="butt")
    x = np.linspace(20, 80, 501)
    population.plot(x, law.pdf(x), color=ink, lw=1.15, ls=(0, (3, 2)))
    handles = [Line2D([], [], color=ink, lw=1.15, ls=(0, (3, 2)), label=r"Original $P$"),
               Line2D([], [], color=BLUE, lw=1.6, label=r"Local tilt $P_h$")]
    population.legend(handles=handles, ncol=2, loc="lower center",
                      bbox_to_anchor=(.5, 1.015), handlelength=2, columnspacing=1.3,
                      borderaxespad=0)

    navy = "#10384f"
    captions = [
        (.253, "In-sample stability", r"$\widehat{\theta} \to \widehat{\theta}^{(-S)}$",
         "cmr10", .82),
        (.753, "Population stability (our method)",
         r"$\widehat{\boldsymbol{\theta}} \to \widehat{\boldsymbol{\theta}}(\boldsymbol{h})$",
         "cmb10", 1.0),
    ]
    for center, title, transition, family, opacity in captions:
        fig.text(center, .177, title, fontsize=12.5, family=family, color=navy, alpha=opacity,
                 ha="center", va="baseline")
        fig.text(center, .045, transition, fontsize=16, color=navy, alpha=opacity,
                 ha="center", va="baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
