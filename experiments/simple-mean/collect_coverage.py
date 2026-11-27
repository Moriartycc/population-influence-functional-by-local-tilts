"""Pool the disjoint Slurm blocks of the 10,000-repetition empirical coverage run."""
import argparse
import csv
import math
from pathlib import Path


def collect(parts, output, first=1000, blocks=100, block_size=100):
    sizes = (500, 1000, 1500, 2500)
    budgets = [0.05 + 0.90*i/19 for i in range(20)]
    totals = {(n, i): 0 for n in sizes for i in range(len(budgets))}
    for task in range(blocks):
        seen = set()
        with (parts / f"block-{task}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                n = int(row["n"])
                gamma = float(row["gamma"])
                i = round((gamma-0.05)*19/0.90)
                key = (n, i)
                hits = int(row["empirical_hits"])
                if (key not in totals or key in seen or
                    not math.isclose(gamma, budgets[i], abs_tol=1e-13, rel_tol=0) or
                    float(row["kappa"]) != 0.96 or int(row["resamples"]) != n or
                    int(row["first_trial"]) != first+task*block_size or
                    int(row["trials"]) != block_size or not 0 <= hits <= block_size):
                    raise ValueError(f"Unexpected trial block or coverage row in task {task}: {row}")
                seen.add(key)
                totals[key] += hits
        if seen != totals.keys():
            raise ValueError(f"Incomplete task {task}: {len(seen)} of {len(totals)} settings")
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kappa","n","gamma","trials","resamples","empirical_hits"))
        for (n, i), hits in totals.items():
            writer.writerow((0.96, n, budgets[i], blocks*block_size, n, hits))
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.parts, args.output)
