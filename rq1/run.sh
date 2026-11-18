#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${RQ1_PYTHON:-work/rq1-tutorial-venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${RQ1_HISTORY_POLICY:-all}" in
    all) run_name=rq1-all-history ;;
    five) run_name=rq1-future ;;
    *) echo "RQ1_HISTORY_POLICY must be all or five" >&2; exit 1 ;;
esac
export RQ1_FUTURE_WORK="${RQ1_FUTURE_WORK:-$PWD/work/$run_name-reproduction}"
export RQ1_FUTURE_RESULTS="${RQ1_FUTURE_RESULTS:-$RQ1_FUTURE_WORK/results}"
mkdir -p "$RQ1_FUTURE_WORK"
exec 9>"$RQ1_FUTURE_WORK/run.lock"
flock -n 9 || { echo "This experiment directory is already in use." >&2; exit 1; }
"$py" - <<'PY'
import faiss
import numpy
if (faiss.__version__, numpy.__version__) != ("1.15.1", "2.1.3"):
    raise SystemExit("Install rq1/requirements-tutorial.txt in the tutorial environment.")
PY
trainer="$RQ1_FUTURE_WORK/train"
g++ -O3 -march=native -std=c++17 -fno-math-errno rq1/optimizer/train.cpp -o "$trainer"
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
    folder="$RQ1_FUTURE_WORK/$category"
    "$py" rq1/future.py prepare "$category"
    for seed in 42 43 44; do
        "$trainer" "$folder" "$folder/$seed/adam" "$seed" adam 50
        "$py" rq1/future.py evaluate "$category" "$seed"
    done
done
"$py" rq1/future_summary.py
