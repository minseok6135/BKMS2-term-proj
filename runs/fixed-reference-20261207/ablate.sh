#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
cats=(Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing)
catname=${cats[SLURM_ARRAY_TASK_ID/3]}
seed=$((42+SLURM_ARRAY_TASK_ID%3))
root=/shared/s2/lab01/jihwanyu/BKMS2-term-proj
cd "$root/runs/fixed-reference-20261207/$catname"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
exec "$root/.venv/bin/python" -u "$root/experiments/build_signal_ablation.py" "$catname" "$seed"
