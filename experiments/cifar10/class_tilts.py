"""Exact frozen-feature ridge softmax refits for Section 7.3 (CPU, NumPy/SciPy)."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.special import logsumexp, softmax


CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SEED = 20261127
C = 8
TILTS = (.0001, .01, .025, .05, .1, .2)


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    temp.replace(path)


def baseline_factor(x, initial):
    """Rebuild the original-data softmax Hessian once as a CG preconditioner."""
    n, d = x.shape
    p = softmax(x @ initial, axis=1)
    k = p.shape[1]
    hessian = np.zeros((k*d, k*d), order="F")
    for c in range(k):
        for j in range(c+1):
            w = p[:, c] * (float(j == c) - p[:, j]) / n
            hessian[c*d:(c+1)*d, j*d:(j+1)*d] = x.T @ (x * w[:, None])
    hessian[np.diag_indices_from(hessian)] += 1/(C*n)
    return cholesky(hessian, lower=True, overwrite_a=True, check_finite=False)


def solve_spd(apply, factor, rhs, tol):
    """Use original-data curvature to precondition exact current-sample solves."""
    def precondition(r):
        d, k, nrhs = r.shape
        z = cho_solve((factor, True), r.transpose(1, 0, 2).reshape(k*d, nrhs), check_finite=False)
        return z.reshape(k, d, nrhs).transpose(1, 0, 2)
    x = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = precondition(residual)
    rho = np.sum(residual*direction, axis=(0, 1))
    squared = np.sum(residual**2, axis=(0, 1))
    initial = squared.copy()
    for i in range(201):
        active = squared > (tol**2) * initial
        if not np.any(active):
            err = np.linalg.norm((apply(x)-rhs).reshape(-1, rhs.shape[-1]), axis=0)
            rel = np.max(err / np.maximum(np.sqrt(initial), 1e-30))
            if rel > max(3*tol, 1e-11):
                raise ArithmeticError(f"CG true relative residual {rel:g}")
            return x, i, float(rel)
        direction[:, :, ~active] = 0
        h_direction = apply(direction)
        denom = np.sum(direction*h_direction, axis=(0, 1))
        if np.any(denom[active] <= 0):
            raise ArithmeticError("Nonpositive softmax curvature")
        alpha = np.divide(rho, denom, out=np.zeros_like(rho), where=active)
        x += direction * alpha
        residual -= h_direction * alpha
        new_squared = np.sum(residual**2, axis=(0, 1))
        z = precondition(residual)
        new_rho = np.sum(residual*z, axis=(0, 1))
        beta = np.divide(new_rho, rho, out=np.zeros_like(rho), where=active)
        direction = z + direction * beta
        squared = new_squared
        rho = new_rho
    raise ArithmeticError("CG iteration limit")


class Fit:
    def __init__(self, features, labels, weights, factor):
        self.n = len(labels)
        if np.any(weights < 0) or not np.isclose(weights.sum(), self.n, rtol=0, atol=1e-8):
            raise ValueError("Expected nonnegative normalized weights")
        keep = weights > 0
        self.x = features if keep.all() else features[keep]
        self.y = labels[keep]
        self.w = weights[keep] / self.n
        self.rows = np.arange(len(self.y))
        self.ridge = 1 / (C*self.n)
        self.factor = factor

    def state(self, b):
        logits = self.x @ b
        p = softmax(logits, axis=1)
        score = p.copy()
        score[self.rows, self.y] -= 1
        score *= self.w[:, None]
        gradient = self.x.T @ score + self.ridge*b
        return p, score, gradient

    def objective(self, b):
        logits = self.x @ b
        return self.w @ (logsumexp(logits, axis=1) - logits[self.rows, self.y]) + .5*self.ridge*np.sum(b*b)

    def curvature(self, p, v):
        d, k, nrhs = v.shape
        xv = (self.x @ v.reshape(d, -1)).reshape(-1, k, nrhs)
        xv -= np.einsum("nk,nkr->nr", p, xv)[:, None, :]
        xv *= (p*self.w[:, None])[:, :, None]
        return (self.x.T @ xv.reshape(len(p), -1)).reshape(v.shape) + self.ridge*v

    def optimize(self, initial):
        b = initial.copy()
        for iteration in range(21):
            p, score, g = self.state(b)
            residual = float(np.abs(g).max())
            if residual <= 3e-13:
                return b, p, score, iteration, residual
            # Equal shifts of all logits cancel from the likelihood; ridge fixes that mode at zero.
            g -= g.mean(axis=1, keepdims=True)
            tol = min(.05, max(1e-7, 5*np.sqrt(residual)))
            step, _, _ = solve_spd(lambda v: self.curvature(p, v), self.factor, g[:, :, None], tol)
            step = step[:, :, 0]
            step -= step.mean(axis=1, keepdims=True)
            old = self.objective(b)
            for exponent in range(16):
                trial = b - step / (2**exponent)
                if self.objective(trial) <= old + 8*np.finfo(float).eps:
                    b = trial
                    break
            else:
                raise ArithmeticError("Newton backtracking failed")
        raise ArithmeticError("Newton iteration limit")

    def influences(self, p, score):
        k = len(CLASSES)
        gradients = np.empty((self.x.shape[1], k, k))
        total = self.x.T @ score
        for j in range(k):
            keep = self.y == j
            gradients[:, :, j] = self.x[keep].T @ score[keep] - self.w[keep].sum()*total
        gradients -= gradients.mean(axis=1, keepdims=True)
        return solve_spd(lambda v: self.curvature(p, v), self.factor, -gradients, 2e-8)


def effects(theta, delta):
    norms = np.linalg.norm(theta, axis=0)
    unit = theta/norms
    axial = np.einsum("dk,dkr->kr", unit, delta)
    tangential = np.linalg.norm(delta - unit[:, :, None]*axial[None, :, :], axis=0)
    return np.column_stack(((tangential/norms[:, None]).sum(axis=0),
                            (np.abs(axial)/norms[:, None]).sum(axis=0))) / np.sqrt(len(norms))


def movements(baseline, tilted):
    norms, new = np.linalg.norm(baseline, axis=0), np.linalg.norm(tilted, axis=0)
    angular = np.linalg.norm(tilted/new - baseline/norms, axis=0)
    radial = np.abs(new/norms-1)
    return np.array([angular.sum(), radial.sum()]) / np.sqrt(len(norms))


def run(root, mode, first, count):
    start = monotonic()
    z = np.load(root / "features.npy", mmap_mode="r")
    y = np.load(root / "labels.npy").reshape(-1).astype(int)
    n = len(y)
    if z.shape != (50000, 512) or not np.array_equal(np.bincount(y), np.full(len(CLASSES), 5000)):
        raise ValueError("Unexpected archived class counts")
    if mode == "base":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=C, fit_intercept=False, solver="lbfgs",
                                   tol=1e-10, max_iter=1000)
        initial = model.fit(z, y).coef_.T.copy()
        initial -= initial.mean(axis=1, keepdims=True)
        factor = baseline_factor(z, initial)
        np.save(root / "factor.npy", factor)
        fit = Fit(z, y, np.ones(n), factor)
        b, p, score, iterations, grad = fit.optimize(initial)
        delta, steps, residual = fit.influences(p, score)
        values = effects(b, delta)
        np.save(root / "base.npy", b)
        write_csv(root / "class-effects.csv", ("class", "angular", "radial"), zip(CLASSES, *values.T))
        winners = values.argmax(axis=0)
        refits = []
        for j in np.unique(winners):
            group = y == j
            for t in TILTS:
                weights = (1+t*group)/(1+t*group.mean())
                fitted, _, _, iters, err = Fit(z, y, weights, factor).optimize(b)
                actual = movements(b, fitted)
                if t == TILTS[0]:
                    np.testing.assert_allclose(actual / t, values[j], rtol=5e-4, atol=1e-7)
                refits.append((CLASSES[j], t, t*values[j, 0], actual[0], t*values[j, 1], actual[1], iters, err))
        write_csv(root / "weighted-refits.csv", ("class", "t", "angular_predicted", "angular_actual",
                  "radial_predicted", "radial_actual", "iterations", "gradient_max"), refits)
        diagnostics = dict(iterations=iterations, gradient_max=grad, influence_iterations=steps,
                           influence_relative_residual=residual, objective=fit.objective(b),
                           training_accuracy=float(np.mean(p.argmax(axis=1) == y)),
                           starting_max_coefficient_change=float(np.abs(b-initial).max()),
                           elapsed_seconds=monotonic()-start)
        (root / "fit-checks.json").write_text(json.dumps(diagnostics, indent=2))
        print(diagnostics, flush=True)
    else:
        base = np.load(root / "base.npy")
        factor = np.load(root / "factor.npy", mmap_mode="r")
        parts = root / "parts"
        parts.mkdir(exist_ok=True)
        for index in range(first, first+count):
            path = parts / f"draw-{index:04d}.csv"
            if path.exists():
                continue
            tick = monotonic()
            rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
            counts = np.bincount(rng.integers(n, size=n), minlength=n)
            fit = Fit(z, y, counts, factor)
            b, p, score, iters, grad = fit.optimize(base)
            delta, steps, residual = fit.influences(p, score)
            values = effects(b, delta)
            write_csv(path, ("draw", "class", "angular", "radial", "iterations", "gradient_max",
                             "influence_iterations", "influence_relative_residual"),
                      ((index, c, a, r, iters, grad, steps, residual) for c, (a, r) in zip(CLASSES, values)))
            print(f"draw {index}: {monotonic()-tick:.2f}s, Newton {iters}, CG {steps}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["base", "bootstrap"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.mode, args.first, args.count)
