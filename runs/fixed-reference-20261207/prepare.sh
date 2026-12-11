#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
cats=(Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing)
catname=${cats[$SLURM_ARRAY_TASK_ID]}
root=/shared/s2/lab01/jihwanyu/BKMS2-term-proj
base=$root/runs/fixed-reference-20261207
mkdir -p "$base/$catname"
cd "$base/$catname"
export PYTHONPATH="$root/experiments" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
py="$root/.venv/bin/python"
mkdir -p raw work/rq1-all-history runs/rare_product_text
ln -sfn "$root/raw/$catname.csv.gz" "raw/$catname.csv.gz"
meta="raw/meta_$catname.jsonl.gz"
"$py" -c 'from pathlib import Path; from split import prepare; import sys; prepare(sys.argv[1],Path("raw"),Path("work/rq1-all-history"))' "$catname"
"$py" -c 'from pathlib import Path; from pipeline import compile_trainer; compile_trainer(Path("work"),"g++")'
for seed in 42 43 44; do
 "$py" -c 'from pathlib import Path; from pipeline import train_model; import sys; train_model(Path("work/rq1-all-history")/sys.argv[1],int(sys.argv[2]),Path("work/bin/train").resolve())' "$catname" "$seed" > "train-$seed.log" 2>&1 &
 train_pids+=($!)
done
"$py" "$root/experiments/native/build_hnsw.py" "$root/work/validation-20261207/vendor/faiss-1.15.1" --output-root runs
"$py" "$root/experiments/similar_reviewers.py" candidates --category "$catname"
"$py" "$root/experiments/dual_group_reviewers.py" candidates --category "$catname"
"$py" "$root/experiments/rare_product_text.py" catalog "$catname"
while ! test -s "$meta.source.json" && ! test -s "raw/meta_$catname.jsonl.source.json"; do sleep 10; done
"$py" "$root/experiments/hnsw_hybrid_search.py" prepare "$catname"
for pid in "${train_pids[@]}"; do wait "$pid"; done
