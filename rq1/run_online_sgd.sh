#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${RQ1_PYTHON:-.venv/bin/python}"
# Keep the recorded run available when reproducing with a fresh graph build.
export RQ1_WORK="${RQ1_WORK:-$PWD/work/rq1-reproduction}"
export RQ1_RESULTS="${RQ1_RESULTS:-$RQ1_WORK/results}"
mkdir -p "$RQ1_WORK"
exec 9>"$RQ1_WORK/run.lock"
flock -n 9 || { echo 'The RQ1 workflow is already running.' >&2; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
g++ -O3 -march=native -std=c++17 rq1/bpr.cpp -o "$RQ1_WORK/bpr"
for cat in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
    "$py" rq1/prepare.py "$cat"
    for seed in 42 43 44; do
        split="$RQ1_WORK/$cat"
        "$RQ1_WORK/bpr" "$split" "$split/$seed" "$seed"
        "$py" rq1/evaluate.py "$cat" "$seed"
    done
done
"$py" rq1/summarize.py
