"""Independent dense Newton/Cholesky check of a saved bootstrap draw and the frozen inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


def dense_system(x, y, theta, ridge):
    n, d = x.shape
    k = len(theta)
    p = softmax(x @ theta.T, axis=1)
    score = p.copy()
    score[np.arange(n), y] -= 1
    grad = score.T @ x / n + ridge*theta
    h = np.zeros((k*d,k*d), order="F")
    for a in range(k):
        for b in range(a+1):
            w = p[:,a]*((a==b)-p[:,b]) / n
            h[a*d:(a+1)*d,b*d:(b+1)*d] = x.T @ (w[:,None]*x)
    h[np.diag_indices_from(h)] += ridge
    return score, grad, cho_factor(h, lower=True, overwrite_a=True, check_finite=False)


def audit(data, root, draw):
    x = np.load(data / "features.npy", mmap_mode="r")
    y = np.load(data / "labels.npy").ravel().astype(int)
    theta = np.load(root / "base.npy").T
    n, d = x.shape
    k = len(theta)
    ridge = 1/(8*n)
    rng = np.random.default_rng(41212)
    v = rng.normal(size=theta.shape)
    v /= np.linalg.norm(v)

    def gradient(t):
        p = softmax(x @ t.T, axis=1)
        p[np.arange(n),y] -= 1
        return p.T @ x / n + ridge*t

    def loss(t):
        logits = x @ t.T
        return (logsumexp(logits,axis=1)-logits[np.arange(n),y]).mean()+ridge*np.sum(t*t)/2

    eps = .0001
    t = theta + .1*v
    directional = (loss(t+eps*v)-loss(t-eps*v))/(2*eps)
    np.testing.assert_allclose(directional, np.sum(gradient(t)*v), rtol=1e-6)
    p = softmax(x@theta.T, axis=1)
    xv = x@v.T
    hvp = (p*(xv-(p*xv).sum(axis=1,keepdims=True))).T @ x/n+ridge*v
    diff = (gradient(theta+eps*v)-gradient(theta-eps*v))/(2*eps)
    curvature_error = float(np.linalg.norm(diff-hvp)/np.linalg.norm(hvp))
    assert curvature_error < 1e-6
    # Materialize repeated image rows. The production run represents the same resample by counts.
    idx = np.random.default_rng(np.random.SeedSequence([20261127, draw])).integers(n, size=n)
    xb, yb = x[idx], y[idx]
    b = np.zeros_like(theta)
    for iteration in range(35):
        score, g, factor = dense_system(xb, yb, b, ridge)
        if abs(g).max() < 3e-13:
            break
        step = cho_solve(factor, g.ravel(), check_finite=False).reshape(k,d)
        def objective(t):
            z = xb @ t.T
            return (logsumexp(z,axis=1)-z[np.arange(n),yb]).mean()+ridge*np.sum(t*t)/2
        old = objective(b)
        for back in range(20):
            candidate = b - step / 2**back
            if objective(candidate) <= old+2e-15:
                b = candidate
                break
        else:
            raise ArithmeticError("Dense Newton line search failed")
    else:
        raise ArithmeticError("Dense Newton verification failed to converge")
    full_score = score.T@xb/n
    norms = np.linalg.norm(b, axis=1)
    unit = b/norms[:,None]
    values = []
    for j in range(k):
        mask = yb==j
        gdot = score[mask].T@xb[mask]/n - mask.mean()*full_score
        change = -cho_solve(factor, gdot.ravel(), check_finite=False).reshape(k,d)
        projection = np.sum(change*unit, axis=1)
        angular = np.linalg.norm(change-projection[:,None]*unit,axis=1)/norms
        radial = np.abs(projection)/norms
        values.append([angular.sum()/np.sqrt(k), radial.sum()/np.sqrt(k)])
    saved = root / "parts" / f"draw-{draw:04d}.csv"
    with saved.open(newline="") as stream:
        reported = np.array([[float(r["angular"]),float(r["radial"])] for r in csv.DictReader(stream)])
    error = float(np.abs(values-reported).max())
    np.testing.assert_allclose(values,reported,rtol=2e-6,atol=2e-8)
    result = dict(draw=draw, newton_updates=iteration, gradient_max=float(abs(g).max()),
                  max_effect_discrepancy=error, independent_maxima=np.max(values,axis=0).tolist(),
                  baseline_mean_gradient_max=float(np.abs(gradient(theta)).max()),
                  finite_difference_hessian_relative_error=curvature_error)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--draw",type=int,default=0)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        checked = audit(args.data,args.root,args.draw)
    print(json.dumps(checked,indent=2))
    (args.root / f"dense-check-{args.draw:04d}.json").write_text(json.dumps(checked,indent=2)+"\n")
