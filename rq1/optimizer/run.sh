#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${RQ1_PYTHON:-.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export RQ1_WORK="${RQ1_WORK:-$PWD/work/rq1}"
export RQ1_OPT_WORK="${RQ1_OPT_WORK:-$PWD/work/rq1-optimizer-reproduction}"
export RQ1_OPT_RESULTS="${RQ1_OPT_RESULTS:-$RQ1_OPT_WORK/results}"
mkdir -p "$RQ1_OPT_WORK" "$RQ1_OPT_RESULTS"
exec 9>"$RQ1_OPT_WORK/run.lock"
flock -n 9 || { echo 'Comparison is already running.' >&2; exit 1; }
g++ -O3 -march=native -std=c++17 -fno-math-errno rq1/optimizer/train.cpp -o "$RQ1_OPT_WORK/train"
g++ -O3 -march=native -std=c++17 rq1/bpr.cpp -o "$RQ1_OPT_WORK/online"
"$py" rq1/optimizer/verify.py "$RQ1_OPT_WORK/train" "$RQ1_OPT_RESULTS/optimizer_verification.json"
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
    split="$RQ1_WORK/$category"
    if [[ ! -f "$split/split.json" ]]; then "$py" rq1/prepare.py "$category"; fi
    for seed in 42 43 44; do
        out="$RQ1_OPT_WORK/$category/$seed"
        if [[ ! -f "$split/$seed/training.csv" ]]; then "$RQ1_OPT_WORK/online" "$split" "$out/online_sgd" "$seed"; fi
        for method in adam batch_sgd; do
            "$RQ1_OPT_WORK/train" "$split" "$out/$method" "$seed" "$method" 50
        done
        "$py" rq1/optimizer/compare.py evaluate "$category" "$seed"
    done
done
"$py" rq1/optimizer/compare.py summarize
