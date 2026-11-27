"""Check each optimizer against exhaustive interval searches on small weighted samples."""
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np

from asymmetric_design import GAMMAS, KAPPA, endpoints


def exhaustive_on_grid(w, count, edges, gamma):
    # Any winning component can shrink to the outermost occupied cells it covers.
    cell = np.searchsorted(edges[1:-1], w, side="left")
    mean = np.average(np.abs(w), weights=count)
    scores = np.bincount(cell, count * (np.abs(w) - mean) / sum(count), minlength=len(edges)-1)
    occupied = np.unique(cell[count > 0])
    cumulative = np.r_[0, np.cumsum(scores)]
    intervals = [(i,j+1,edges[j+1]-edges[i],cumulative[j+1]-cumulative[i])
                 for i in occupied for j in occupied if j >= i]
    bound = gamma*(1 + KAPPA**2) + 1e-12
    feasible = [item for item in intervals if item[2] <= bound]
    one = max([0.] + [s for i,j,m,s in feasible])
    two = max([one] + [v+z for i,j,m,v in feasible for k,l,p,z in feasible
                       if j < k and m+p <= bound])
    return np.array([one, two])


def rank_reference(w, count, gamma):
    y = np.repeat(np.abs(w), count)
    score = (y-y.mean()) / len(y)
    best = np.zeros(2)
    for mask in product([0,1], repeat=len(y)):
        if sum(mask) > int(len(y)*gamma+1e-10):
            continue
        blocks = sum(m and not prev for prev,m in zip((0,*mask),mask))
        if 1 <= blocks <= 2:
            best[blocks-1:] = np.maximum(best[blocks-1:], np.dot(score,mask))
    return best


def empirical_reference(w, count, gamma, rule):
    score = count * (np.abs(w)-np.average(np.abs(w), weights=count)) / len(w)
    mass = np.ones(len(w), dtype=int) if rule == "original" else count
    best = np.zeros(2)
    for mask in product([0,1], repeat=len(w)):
        if np.dot(mask,mass) > int(len(w)*gamma+1e-10):
            continue
        runs = sum(v and not prev for prev,v in zip((0,*mask),mask))
        if 1 <= runs <= 2:
            best[runs-1:] = np.maximum(best[runs-1:],np.dot(score,mask))
    return best


if __name__ == "__main__":
    executable, specification = map(lambda p: str(Path(p).resolve()), sys.argv[1:3])
    mode = sys.argv[3] if len(sys.argv) > 3 else "100"
    empirical = mode in ("resample","original")
    bins = None if empirical else int(mode)
    rng = np.random.default_rng(96)
    for trial in range(12):
        w = np.sort(rng.uniform(-KAPPA**2, 1, 9))
        count = np.ones(9,dtype=int) if trial < 4 else rng.multinomial(9, np.ones(9)/9)
        data = "".join(f"{value:.17g} {mass}\n" for value,mass in zip(w,count))
        args = [executable,specification,"--check","-"]
        if empirical:
            args.append(mode)
        result = subprocess.check_output(args,input=data,text=True)
        got = np.fromstring(result, sep=" ").reshape(len(GAMMAS), 4, 2)
        for i,gamma in enumerate(GAMMAS):
            if empirical:
                expected = empirical_reference(w,count,gamma,mode)
                np.testing.assert_allclose(got[i,0],expected,atol=1e-13,rtol=0)
                continue
            fixed = exhaustive_on_grid(w,count,np.array(endpoints(gamma)),gamma)
            expected = [fixed]
            for m in (bins//2,bins):
                uniform = exhaustive_on_grid(w,count,np.linspace(-KAPPA**2,1,m+1),gamma)
                expected.append(np.maximum(fixed,uniform))
            expected.append(rank_reference(w,count,gamma))
            np.testing.assert_allclose(got[i],expected,atol=1e-13,rtol=0)
    print(f"Passed 240 exhaustive sample/budget checks ({mode}).")
