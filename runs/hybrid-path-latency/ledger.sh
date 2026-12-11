set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
export PYTHONDONTWRITEBYTECODE=1
if [[ $1 == plan ]]; then
  mkdir -p runs/hybrid-path-latency/ledger
  tar -czf runs/hybrid-path-latency/ledger/source.tar.gz experiments/{fixed_score_graph,build_signal_ablation,hnsw_hybrid_search,hnsw_hybrid_build,hnsw_direct_top10,compile_hybrid_path,hybrid_path_graphs,hybrid_path_trace,hybrid_path_summary,check_hybrid_path,hybrid_latency,hybrid_latency_plot}.py runs/hybrid-path-latency/{case,compile,time-suite,summarize,ledger}.sh runs/hybrid-path-latency/register.py
  python3 runs/hybrid-path-latency/register.py plan
  python3 runs/hybrid-path-latency/register.py path
else
  python3 runs/hybrid-path-latency/register.py latency
fi
