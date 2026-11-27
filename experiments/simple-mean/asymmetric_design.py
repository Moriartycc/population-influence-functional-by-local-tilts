"""Population values and fixed endpoint grids for the Section 7.1 experiment."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np


KAPPA = 0.96
GAMMAS = np.linspace(0.05, 0.95, 20)
EXAMPLE_GAMMA = 0.15


def population_mean(kappa):
    return (1 + kappa**4) / (2 * (1 + kappa**2))


def squared_cutoffs(gamma, kappa):
    scale = 1 + kappa**2
    alpha = np.maximum(population_mean(kappa), 1 - scale * gamma)
    beta = np.maximum(alpha, scale * (1 - gamma) / 2)
    return alpha, beta, np.minimum(kappa**2, beta)


def tail_value(lower, upper, kappa):
    mean = population_mean(kappa)
    return (upper - lower) * (upper + lower - 2 * mean) / (2 * (1 + kappa**2))


def population_values(gamma, kappa=KAPPA):
    alpha, beta, left = squared_cutoffs(gamma, kappa)
    return tail_value(alpha, 1, kappa), tail_value(beta, 1, kappa) + tail_value(left, kappa**2, kappa)


def endpoints(gamma):
    # Use w = x |x|, uniform on [-kappa^2, 1], to calculate masses by length.
    k2 = KAPPA**2
    alpha, beta, left = squared_cutoffs(gamma, KAPPA)
    left_one = max(population_mean(KAPPA), k2 - (1 + k2) * gamma)
    knots = [*np.linspace(-k2, 1, 6), 0, -min(k2, left_one), alpha, -left, beta]
    return sorted(set(round(float(k), 14) for k in knots))


def make_grid_file(path):
    budgets = [*GAMMAS, EXAMPLE_GAMMA]
    local_grids = [endpoints(g) for g in budgets]
    knots = sorted(set().union(*local_grids))
    index = {k: i for i, k in enumerate(knots)}
    mean = population_mean(KAPPA)
    # Primitive of (|w| - mean)/(1+kappa^2) for an independent population check.
    primitive = (np.array(knots) * (np.abs(knots) / 2 - mean)) / (1 + KAPPA**2)
    with Path(path).open("w", encoding="ascii") as out:
        print(KAPPA, len(knots), len(budgets), file=out)
        print(*knots, file=out)
        for gamma, grid in zip(budgets, local_grids):
            indices = [index[k] for k in grid]
            bound = gamma * (1 + KAPPA**2) + 5e-14
            singles = [(i, j) for i, j in combinations(indices, 2)
                       if knots[j] - knots[i] <= bound]
            doubles = [(i, j, k, l) for i, j, k, l in combinations(indices, 4)
                       if knots[j] - knots[i] + knots[l] - knots[k] <= bound]
            one = max(primitive[j] - primitive[i] for i, j in singles)
            two = max([one] + [primitive[j] - primitive[i] + primitive[l] - primitive[k]
                               for i, j, k, l in doubles])
            np.testing.assert_allclose([one, two], population_values(gamma), atol=1e-13, rtol=0)
            print(gamma, one, two, len(singles), len(doubles), file=out)
            for pair in singles:
                print(*pair, file=out)
            for pair in doubles:
                print(*pair, file=out)


if __name__ == "__main__":
    make_grid_file(sys.argv[1])
