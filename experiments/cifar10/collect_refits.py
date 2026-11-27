"""Validate and pool independently seeded, full-size CIFAR-10 bootstrap fits."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom
from class_tilts import CLASSES, SEED, write_csv


def collect(root, total):
    with (root / "class-effects.csv").open(newline="") as stream:
        base = list(csv.DictReader(stream))
    if tuple(r["class"] for r in base) != CLASSES:
        raise ValueError("Missing or reordered original class effects")
    points = np.array([[r["angular"], r["radial"]] for r in base], dtype=float)
    center = points.max(axis=0)
    cloud = np.empty((total, 2))
    winners = np.empty((total, 2), dtype=int)
    fit_errors, solve_errors = [], []
    for i in range(total):
        with (root / "parts" / f"draw-{i:04d}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if tuple(r["class"] for r in rows) != CLASSES or any(int(r["draw"]) != i for r in rows):
            raise ValueError(f"Incomplete or misplaced draw {i}")
        values = np.array([[r["angular"], r["radial"]] for r in rows], dtype=float)
        grad = float(rows[0]["gradient_max"])
        solve = float(rows[0]["influence_relative_residual"])
        if (not np.isfinite(values).all() or np.any(values < 0) or
                not 0 <= grad <= 3e-13 or not 0 <= solve <= 6e-8):
            raise ValueError(f"Invalid estimates or solver residuals in draw {i}")
        winners[i] = np.argmax(values, axis=0)
        cloud[i] = values.max(axis=0)
        fit_errors.append(grad)
        solve_errors.append(solve)
    distances = np.linalg.norm(cloud - center, axis=1)
    radius = float(np.quantile(distances, .9, method="linear"))
    ordered = np.sort(distances)
    lo, hi = binom.ppf([.025, .975], total, .9).astype(int)
    summary = dict(sample_images=50000, classes=10, features=512, intercept=False, C=8,
                   ridge_in_mean_loss=1/(8*50000), aggregation="sum of 10 classwise relative effects / sqrt(10)",
                   bootstrap_replicates=total, images_per_draw=50000, bootstrap="ordinary full image-level pairs resampling",
                   feature_extractor="frozen", seed=SEED, generator="PCG64(SeedSequence([seed, zero_based_draw]))",
                   nominal_level=.9, quantile="linear", center=center.tolist(), radius=radius,
                   bootstrap_draws_inside=int(np.sum(distances<=radius)),
                   radius_mc_interval_95=[float(ordered[max(lo-1, 0)]), float(ordered[min(hi, total-1)])],
                   point_maximizers=[CLASSES[j] for j in points.argmax(axis=0)],
                   bootstrap_max_gradient=max(fit_errors), bootstrap_max_relative_solve_residual=max(solve_errors),
                   bootstrap_maximizer_counts={name:dict(zip(CLASSES, np.bincount(winners[:,k], minlength=10).tolist()))
                                               for k,name in enumerate(("angular","radial"))})
    write_csv(root / "bootstrap-maxima.csv", ("draw","angular","radial","angular_class","radial_class","distance"),
              ((i,*cloud[i],CLASSES[winners[i,0]],CLASSES[winners[i,1]],distances[i]) for i in range(total)))
    (root / "bootstrap-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("total", type=int)
    args = parser.parse_args()
    collect(args.root, args.total)
