#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
root=/shared/s2/lab01/jihwanyu/BKMS2-term-proj
cd "$root/runs/fixed-reference-20261207/Health_and_Household"
export PYTHONPATH="$root/experiments" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
"$root/.venv/bin/python" -c 'from pathlib import Path; from pipeline import train_model; import sys; train_model(Path("work/rq1-all-history/Health_and_Household"),int(sys.argv[1]),Path("work/bin/train").resolve())' "$((SLURM_ARRAY_TASK_ID + 42))"
