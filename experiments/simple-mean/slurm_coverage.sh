#!/usr/bin/env bash
# Run from the staged experiment directory on a Slurm cluster.
set -euo pipefail

case "${1:-submit}" in
  worker)
    task=${SLURM_ARRAY_TASK_ID:?}
    partial="parts/block-${task}.${SLURM_JOB_ID}.tmp"
    ./coverage-run --empirical-block grid.txt "$partial" "$((1000+100*task))" 100
    mv -f -- "$partial" "parts/block-${task}.csv"
    exit 0
    ;;
  collect)
    python3 collect_coverage.py parts coverage.csv
    exit 0
    ;;
  submit) ;;
  *) echo "Use submit, worker, or collect" >&2; exit 2 ;;
esac

mkdir -p logs parts
exec 9>.submit.lock
flock -n 9 || { echo "Another submission is in progress" >&2; exit 1; }
resources=(--parsable --ntasks=1 --cpus-per-task=1 --mem=1G)
if [[ ! -s array.jobid ]]; then
    g++ -std=c++17 -O3 -pthread rerun_asymmetric.cpp -o coverage-run
    sbatch "${resources[@]}" --job-name=tilts-coverage --array=0-99%20 --time=02:00:00 \
        --output='logs/coverage-%A_%a.log' slurm_coverage.sh worker > array.jobid.tmp
    mv array.jobid.tmp array.jobid
fi
array=$(cut -d';' -f1 array.jobid)
if [[ ! -s collect.jobid ]]; then
    sbatch "${resources[@]}" --job-name=tilts-collect --time=00:05:00 \
        --dependency="afterok:$array" --kill-on-invalid-dep=yes --output='logs/collect-%j.log' \
        slurm_coverage.sh collect > collect.jobid.tmp
    mv collect.jobid.tmp collect.jobid
fi
printf 'Coverage array %s\nCollector %s\n' "$array" "$(cut -d';' -f1 collect.jobid)"
