# One- and two-interval tilts in simulated mean estimation

Paper Figure 2 (arXiv v1) uses `Y = X²` with density `2|x|/(1 + κ²)` for `X` on `[−κ, 1]` and `κ = 0.96`. For each mass budget, we maximize the centered influence over one interval or a union of two intervals. The empirical mass constraint counts all occurrences of a value in each bootstrap sample. The [population calculation](asymmetric_design.py) uses the coordinate `w = x|x|`, and the [empirical calculation](empirical_intervals.h) searches sorted observations.

The [coverage table](results/coverage.csv) records 10,000 trials at each of four sample sizes and 20 mass budgets. Each trial uses `n` ordinary bootstrap resamples of size `n`. Figure 2(c) uses a separate sample of size 2,500 at mass budget 0.15. The joint 90% set uses the empirical 90th percentile of the bootstrap distances.

## Render from saved results

From the repository root, run `python reproduce.py 1`. From this directory, run `python plot_rerun.py results output`.

## Run the simulation

The following commands use a C++17 compiler and a shell on Linux or macOS. From this directory, run

```sh
mkdir -p ../../local-only/mean
run=../../local-only/mean
python asymmetric_design.py "$run/grid.txt"
c++ -std=c++17 -O3 -pthread rerun_asymmetric.cpp -o "$run/coverage-run"
python check_asymmetric.py "$run/coverage-run" "$run/grid.txt" resample
"$run/coverage-run" "$run/grid.txt" --example "$run/empirical-bootstrap-example.csv" resample
```

The check compares both maxima with exhaustive interval searches, including samples with repeated observations. The illustrative sample uses trial 500. Its saved output was generated with MSVC. C++ standard libraries may give different draws from the same seed.

To run all 10,000 coverage trials on a Slurm cluster, submit the following from the same experiment directory. Set your site's `SBATCH_ACCOUNT` and `SBATCH_PARTITION` if required.

```sh
cp rerun_asymmetric.cpp empirical_intervals.h collect_coverage.py slurm_coverage.sh "$run/"
(cd "$run" && bash slurm_coverage.sh submit)
```

The array covers trial IDs 1000 through 10999 in 100 disjoint blocks and schedules a collector after all blocks succeed. To run without Slurm, use the compiled executable from above.

```sh
mkdir -p "$run/parts"
for block in $(seq 0 99); do
    "$run/coverage-run" --empirical-block "$run/grid.txt" "$run/parts/block-$block.csv" "$((1000+100*block))" 100
done
python collect_coverage.py "$run/parts" "$run/coverage.csv"
```

After collecting coverage, use `python plot_rerun.py "$run" output` to render the simulation results.
