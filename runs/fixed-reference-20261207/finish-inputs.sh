#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
root=/shared/s2/lab01/jihwanyu/BKMS2-term-proj
cats=(Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing)
catname=${cats[$1]}
cd "$root/runs/fixed-reference-20261207/$catname"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$root/.venv/bin/python" "$root/experiments/hnsw_hybrid_search.py" prepare "$catname"
for seed in 42 43 44; do
 while ! test -s "work/rq1-all-history/$catname/$seed/adam/fit.json"; do sleep 10; done
done
