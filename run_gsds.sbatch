#!/bin/bash
#SBATCH --job-name=bkms-census
#SBATCH --partition=P2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/s2/minseokkang/BKMS/amazon_2023_census
#SBATCH --output=/home/s2/minseokkang/BKMS/amazon_2023_census/logs/slurm-%j.out

set -euo pipefail
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
scontrol show job "$SLURM_JOB_ID" > evidence/slurm_job.txt
.venv/bin/python -m unittest discover -s tests -v > evidence/synthetic_tests.log 2>&1
.venv/bin/python src/run.py --root "$PWD" --retry-failed
