set -eu
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python experiments/compile_hybrid_path.py work/validation-20261207/vendor/faiss-1.15.1 runs/hybrid-path-latency/path.so
