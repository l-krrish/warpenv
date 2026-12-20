#!/usr/bin/env bash
# Batch version of the time-to-solve sweep for SLURM clusters (e.g. CSC tiramisu).
#   sbatch scripts/sweep.sbatch            # then: tail -f slurm-<jobid>.out
# The sweep is resumable, so resubmitting after a timeout continues where it stopped.
#SBATCH --job-name=warpenv-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
set -euo pipefail
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100
cd "${SLURM_SUBMIT_DIR:-$HOME/warpenv}"
source ~/venvs/warpenv/bin/activate
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nice python scripts/solve_sweep.py --env cartpole --out results/solve_cartpole.csv
python scripts/plot_solve.py results/solve_cartpole.csv --out results/solve_cartpole.png
