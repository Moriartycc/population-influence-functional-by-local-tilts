"""Independently check the 768 bootstrap fits by duplicating the sampled rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def coefficients(x, y, weights=None):
    model = LogisticRegression(C=8, fit_intercept=False, solver="newton-cholesky",
                               tol=1e-12, max_iter=100)
    return model.fit(x, y, sample_weight=weights).coef_[0]


def enumerate_intervals(x, y, age, theta):
    """Explicitly form the patient mask for every pair of observed age endpoints."""
    n = len(y)
    p = expit(x @ theta)
    hessian_sum = x.T @ ((p * (1-p))[:, None] * x) + np.eye(x.shape[1]) / 8
    penalized_score = (p-y)[:, None]*x + theta / (8*n)
    patient_derivatives = -np.linalg.solve(hessian_sum, penalized_score.T).T
    ages = np.unique(age)
    a, b = np.triu_indices(len(ages))
    masks = (ages[a, None] <= age) & (age <= ages[b, None])
    sizes = masks.sum(axis=1)
    valid = sizes <= n*.2
    relative = masks[valid] @ patient_derivatives / np.linalg.norm(theta)
    unit = theta / np.linalg.norm(theta)
    axial = relative @ unit
    effects = np.column_stack((np.linalg.norm(relative - np.outer(axial, unit), axis=1), abs(axial)))
    endpoints = np.column_stack((ages[a[valid]], ages[b[valid]], sizes[valid]))
    return endpoints, effects


def check(path, run):
    frame = pd.read_csv(path)
    predictors = frame.drop(columns="Outcome").astype(float)
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        predictors.loc[predictors[column] == 0, column] = np.nan
    standardized = StandardScaler().fit_transform(predictors.fillna(predictors.median()))
    y, age = frame.Outcome.to_numpy(), frame.Age.to_numpy()
    x = np.column_stack((standardized, np.ones(len(y))))
    summary = json.loads((run / "bootstrap-summary.json").read_text())
    base = coefficients(x, y)
    np.testing.assert_allclose(np.r_[base[-1], base[:-1]], summary["coefficients"], atol=1e-9, rtol=0)
    endpoints, effects = enumerate_intervals(x, y, age, base)
    intervals = pd.read_csv(run / "interval-effects.csv")
    np.testing.assert_array_equal(endpoints, intervals[["age_min", "age_max", "patients"]])
    np.testing.assert_allclose(effects, intervals[["angular", "radial"]], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(endpoints[effects.argmax(axis=0)], [[55, 81, 54], [42, 62, 151]])
    assert len(intervals) == summary["intervals"] == 656
    center = effects.max(axis=0)
    np.testing.assert_allclose(center, summary["center"], atol=1e-9, rtol=0)

    refits = pd.read_csv(run / "weighted-refits.csv")
    assert len(refits) == 12
    for row in refits.itertuples():
        h = (age >= row.age_min) & (age <= row.age_max)
        w = 1 + row.t * h
        refit = coefficients(x, y, w / w.mean())
        actual = [np.linalg.norm(refit/np.linalg.norm(refit) - base/np.linalg.norm(base)),
                  np.linalg.norm(refit)/np.linalg.norm(base)-1]
        np.testing.assert_allclose(actual, [row.angular_actual, row.signed_relative_norm_change],
                                   atol=1e-9, rtol=0)
        predicted = row.t * effects[effects.argmax(axis=0)[int(row.optimizer == "radial")]]
        np.testing.assert_allclose(predicted, [row.angular_predicted, row.radial_predicted], atol=1e-9, rtol=0)
        if row.t == .0001:
            np.testing.assert_allclose(np.abs(actual), predicted, rtol=1e-4, atol=0)

    draws = pd.read_csv(run / "bootstrap-draws.csv")
    assert len(draws) == len(y) == summary["bootstrap_replicates"] == summary["bootstrap_sample_size"] == 768
    np.testing.assert_array_equal(draws.replicate, np.arange(768))
    assert summary["seed"] == 20261126
    rng = np.random.Generator(np.random.PCG64(20261126))
    checked = np.empty((len(draws), 2))
    for i, row in enumerate(draws.itertuples()):
        selected = rng.integers(len(y), size=len(y))
        xb, yb = x[selected], y[selected]
        endpoints, effects = enumerate_intervals(xb, yb, age[selected], coefficients(xb, yb))
        assert len(endpoints) == row.intervals
        winners = endpoints[effects.argmax(axis=0)]
        np.testing.assert_array_equal(winners, [[row.angular_age_min, row.angular_age_max, row.angular_patients],
                                                [row.radial_age_min, row.radial_age_max, row.radial_patients]])
        checked[i] = effects.max(axis=0)
    np.testing.assert_allclose(checked, draws[["angular", "radial"]], rtol=0, atol=1e-9)
    d = np.sort(np.linalg.norm(checked-center, axis=1))
    q = .9 * (len(d)-1)
    j = int(q)
    radius = d[j] + (q-j)*(d[j+1]-d[j])
    np.testing.assert_allclose(radius, summary["radius"], atol=1e-9, rtol=0)
    assert (d <= radius).sum() == summary["bootstrap_draws_inside"]
    print(f"Verified 656 intervals, 12 weighted refits and {len(d)} independently refitted bootstrap pairs.")
    print(f"Radius {radius:.12g}, {sum(d <= radius)} of {len(d)} draws inside.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(args.data, args.run)
