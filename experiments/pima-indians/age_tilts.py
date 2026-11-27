"""Section 7.2 age-interval sensitivities, weighted refits and patient bootstrap.

Run: python age_tilts.py diabetes.csv run-directory
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


PREDICTORS = ("Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age")
IMPUTE = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
C = 8.0
GAMMA = 0.2
SEED = 20261126
TILTS = (0.0001, 0.01, 0.025, 0.05, 0.1, 0.2)


def read_data(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    x = np.column_stack([data[name] for name in PREDICTORS])
    for name in IMPUTE:
        col = x[:, PREDICTORS.index(name)]
        col[col == 0] = np.median(col[col != 0])
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    return np.column_stack([np.ones(len(x)), x]), data["Outcome"], data["Age"].astype(int)


def fit(x, y, weights, start):
    """Minimize the weighted mean 0/1 logistic loss plus ||theta||^2/(2 C n)."""
    n = len(y)
    if np.any(weights < 0) or not np.isclose(weights.sum(), n, rtol=0, atol=1e-10):
        raise ValueError("Weights must be nonnegative and sum to the original sample size")
    ridge = 1 / (C * n)
    penalty = ridge * np.eye(x.shape[1])
    theta = start.copy()
    for _ in range(40):
        eta = x @ theta
        p = expit(eta)
        score = (p - y)[:, None] * x
        gradient = weights @ score / n + ridge * theta
        hessian = x.T @ ((weights * p * (1 - p) / n)[:, None] * x) + penalty
        if np.linalg.norm(gradient, ord=np.inf) < 1e-13:
            return theta, score, hessian
        step = np.linalg.solve(hessian, gradient)
        objective = weights @ (np.logaddexp(0, eta) - y * eta) / n + ridge * (theta @ theta) / 2
        scale = 1.
        for _ in range(25):
            candidate = theta - scale * step
            z = x @ candidate
            loss = weights @ (np.logaddexp(0, z) - y * z) / n + ridge * (candidate @ candidate) / 2
            if loss <= objective + 4 * np.finfo(float).eps:
                break
            scale *= .5
        else:
            raise RuntimeError("Ridge-logistic line search failed")
        theta = candidate
    raise RuntimeError("Ridge-logistic fit did not converge")


def interval_effects(theta, score, hessian, weights, age_values, age_index):
    """Evaluate each distinct nonempty interval membership of admissible mass."""
    n = len(weights)
    counts = np.bincount(age_index, weights=weights, minlength=len(age_values)).astype(int)
    # Differentiating the normalized tilt subtracts the sample mean score.
    centered = score - (weights @ score / n)
    grouped = np.zeros((len(age_values), len(theta)))
    np.add.at(grouped, age_index, weights[:, None] * centered)
    present = counts > 0
    ages = age_values[present]
    count_prefix = np.r_[0, counts[present].cumsum()]
    per_age = -np.linalg.solve(hessian, grouped[present].T).T / n
    prefix = np.vstack([np.zeros_like(theta), per_age.cumsum(axis=0)])
    left, right = np.triu_indices(len(ages))
    size = count_prefix[right+1] - count_prefix[left]
    keep = size <= int(np.floor(n * GAMMA))
    left, right = left[keep], right[keep]
    derivative = prefix[right+1] - prefix[left]
    length = np.linalg.norm(theta)
    unit = theta / length
    projection = derivative @ unit
    angular = np.linalg.norm(derivative - projection[:, None] * unit, axis=1) / length
    radial = np.abs(projection) / length
    return ages[left], ages[right], size[keep], np.column_stack([angular, radial])


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def run(data, directory):
    x, y, age = read_data(data)
    n = len(y)
    if n != 768 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected 768 patients and a binary 0/1 outcome")
    directory.mkdir(parents=True, exist_ok=True)
    ages, group = np.unique(age, return_inverse=True)
    counts = np.ones(n, dtype=int)
    theta, score, hessian = fit(x, y, counts, np.zeros(x.shape[1]))
    lo, hi, size, effects = interval_effects(theta, score, hessian, counts, ages, group)
    columns = ("angular", "radial")
    write_csv(directory / "interval-effects.csv", ("age_min", "age_max", "patients", *columns),
              zip(lo, hi, size, *effects.T))
    winners = effects.argmax(axis=0)
    point = effects.max(axis=0)
    best = {}
    refits = []
    length = np.linalg.norm(theta)
    for stat, idx in zip(columns, winners):
        best[stat] = dict(age_min=int(lo[idx]), age_max=int(hi[idx]), patients=int(size[idx]),
                          angular=float(effects[idx, 0]), radial=float(effects[idx, 1]))
        indicator = (age >= lo[idx]) & (age <= hi[idx])
        for t in TILTS:
            weights = (1 + t * indicator) / (1 + t * indicator.mean())
            tilted, _, _ = fit(x, y, weights, theta)
            shifted_length = np.linalg.norm(tilted)
            angular = np.linalg.norm(tilted / shifted_length - theta / length)
            signed_radial = (shifted_length - length) / length
            refits.append((stat, lo[idx], hi[idx], size[idx], t, t * effects[idx, 0],
                           angular, t * effects[idx, 1], abs(signed_radial), signed_radial))
    write_csv(directory / "weighted-refits.csv",
              ("optimizer", "age_min", "age_max", "patients", "t", "angular_predicted",
               "angular_actual", "radial_predicted", "radial_actual", "signed_relative_norm_change"), refits)

    rng = np.random.Generator(np.random.PCG64(SEED))
    cloud = np.empty((n, 2))
    boot_rows = []
    for b in range(n):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        fitted, grad, hess = fit(x, y, counts, theta)
        lower, upper, patients, values = interval_effects(fitted, grad, hess, counts, ages, group)
        ia, ir = values.argmax(axis=0)
        cloud[b] = values[ia, 0], values[ir, 1]
        boot_rows.append((b, *cloud[b], lower[ia], upper[ia], patients[ia],
                          lower[ir], upper[ir], patients[ir], len(lower)))
    write_csv(directory / "bootstrap-draws.csv",
              ("replicate", *columns, "angular_age_min", "angular_age_max", "angular_patients",
               "radial_age_min", "radial_age_max", "radial_patients", "intervals"), boot_rows)
    distances = np.linalg.norm(cloud - point, axis=1)
    radius = float(np.quantile(distances, .9, method="linear"))
    summary = dict(data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), patients=n,
                   predictors=list(PREDICTORS), median_imputed=list(IMPUTE),
                   coefficient_order=["intercept", *PREDICTORS], coefficients=theta.tolist(),
                   C=C, ridge_in_mean_loss=1/(C*n), mass_budget=GAMMA, intervals=len(lo),
                   maximizers=best, bootstrap_replicates=n, bootstrap_sample_size=n,
                   generator="NumPy PCG64", seed=SEED, nominal_level=.9, quantile="linear",
                   center=point.tolist(), radius=radius, bootstrap_draws_inside=int((distances <= radius).sum()))
    (directory / "bootstrap-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(lo)} intervals, center {point.tolist()}, radius {radius:.12g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.data, args.directory)
