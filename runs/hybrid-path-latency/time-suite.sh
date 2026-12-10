#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" || exit 1
for batch in 0 1 2; do
  steps=()
  for offset in 0 1 2 3; do
    n=$((4*batch+offset))
    SLURM_ARRAY_TASK_ID=$n srun --exact --exclusive -N1 -n1 -c1 --cpu-bind=cores bash runs/hybrid-path-latency/case.sh hybrid_latency >"runs/hybrid-path-latency/time-$SLURM_JOB_ID-$n.log" 2>&1 &
    steps+=($!)
  done
  fail=0
  for p in "${steps[@]}"; do wait "$p" || fail=1; done
  test "$fail" = 0
done
