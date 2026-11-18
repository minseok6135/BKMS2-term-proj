#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${RQ1_PYTHON:-work/rq1-tutorial-venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RQ1_WORK="${RQ1_WORK:-$PWD/work/rq1}"
export RQ1_OPT_WORK="${RQ1_OPT_WORK:-$PWD/work/rq1-optimizer}"
export RQ1_TUTORIAL_WORK="${RQ1_TUTORIAL_WORK:-$PWD/work/rq1-tutorial-reproduction}"
export RQ1_TUTORIAL_RESULTS="${RQ1_TUTORIAL_RESULTS:-$RQ1_TUTORIAL_WORK/results}"
if [[ ! -x "$py" ]] && ! command -v "$py" >/dev/null; then
    echo "Prepare the tutorial Python environment with the commands in rq1/README.md." >&2
    exit 1
fi
"$py" - <<'PYVERSIONS'
import faiss
import numpy
if (faiss.__version__, numpy.__version__) != ("1.15.1", "2.1.3"):
    raise SystemExit("Use rq1/requirements-tutorial.txt for the supplied notebook's package versions.")
PYVERSIONS
mkdir -p "$RQ1_TUTORIAL_WORK"
exec 9>"$RQ1_TUTORIAL_WORK/run.lock"
flock -n 9 || { echo 'This tutorial run is already active.' >&2; exit 1; }

trainer="$RQ1_TUTORIAL_WORK/train"
compiled=false
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
    split="$RQ1_WORK/$category"
    if [[ ! -f "$split/split.json" ]]; then "$py" rq1/prepare.py "$category"; fi
    "$py" rq1/tutorial.py popular "$category"
    for seed in 42 43 44; do
        saved="$RQ1_OPT_WORK/$category/$seed"
        if [[ ! -f "$saved/adam/inputs.json" && ! -f "$saved/evaluation.json" ]]; then
            if [[ "$compiled" == false ]]; then
                g++ -O3 -march=native -std=c++17 -fno-math-errno rq1/optimizer/train.cpp -o "$trainer"
                compiled=true
            fi
            mkdir -p "$saved"
            (
                flock -x 8
                if [[ ! -f "$saved/adam/inputs.json" && ! -f "$saved/evaluation.json" ]]; then
                    "$trainer" "$split" "$saved/adam" "$seed" adam 50
                    "$py" rq1/tutorial.py record-training "$category" "$seed"
                fi
            ) 8>"$saved/tutorial-train.lock"
        fi
        "$py" rq1/tutorial.py build "$category" "$seed"
        "$py" rq1/tutorial.py exact "$category" "$seed"
        "$py" rq1/tutorial.py ann "$category" "$seed"
        "$py" rq1/tutorial.py match "$category" "$seed"
    done
done
notebook="${RQ1_NOTEBOOK:-../file/Tutorial_RecSys_VectorSearch.ipynb}"
if [[ -f "$notebook" ]]; then "$py" rq1/tutorial_parity.py "$notebook"; fi
"$py" rq1/tutorial_summary.py
