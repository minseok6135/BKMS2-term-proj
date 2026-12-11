#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
root=/shared/s2/lab01/jihwanyu/BKMS2-term-proj
cats=(Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing)
category=${cats[SLURM_ARRAY_TASK_ID/3]}
cd "$root/runs/fixed-reference-20261207/$category"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$root/.venv/bin/python" -u "$root/experiments/$1.py" "$category" "$((42+SLURM_ARRAY_TASK_ID%3))"
