#!/usr/bin/env bash
# Every remaining experiment in one job (~30-40 min on an RTX PRO 6000):
#   1. tests (incl. CUDA-graph tests)
#   2. CartPole solve sweep with CUDA graphs        -> results/solve_cartpole_graphs.*
#   3. more gradient steps per big batch (graphs)    -> results/solve_cartpole_minibatches.*
#   4. Snake env throughput, fused vs split obs      -> results/snake_split.csv, snake_obs_modes.png
#   5. Snake PPO training (graphs, split obs)        -> results/snake_train_*.jsonl, snake_curves.png
#   6. Nsight Systems profile, if nsys is installed  -> results/profiles/
# Steps are independent: a failure is logged and the job moves on. Sweeps are resumable.
#
#   sbatch scripts/ablations.sbatch
#SBATCH --job-name=warpenv-ablations
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
set -uo pipefail
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100
cd "${SLURM_SUBMIT_DIR:-$HOME/warpenv}"
source ~/venvs/warpenv/bin/activate
mkdir -p results
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

step() { echo; echo "===== $1 ====="; date; }
run() { "$@" || echo "!!!!! FAILED (exit $?): $*"; }

step "1. tests"
run pytest -q tests

step "2. CartPole sweep with CUDA graphs"
run nice python scripts/solve_sweep.py --env cartpole --backends warpenv --cuda-graphs \
    --variant graphs --out results/solve_cartpole_graphs.csv
run python scripts/plot_solve.py results/solve_cartpole.csv results/solve_cartpole_graphs.csv \
    --out results/solve_graphs_vs_eager.png

step "3. more minibatches per big batch (graphs on)"
for MB in 16 64; do
  run nice python scripts/solve_sweep.py --env cartpole --backends warpenv --cuda-graphs \
      --num-envs 16384 65536 262144 --seeds 0 1 2 --num-minibatches $MB \
      --variant graphs_mb$MB --out results/solve_cartpole_minibatches.csv
done
run python scripts/plot_solve.py results/solve_cartpole_graphs.csv results/solve_cartpole_minibatches.csv \
    --out results/solve_minibatches.png

step "4. Snake throughput: fused vs split obs"
run nice python bench/throughput.py --env snake --backends warpenv-cuda --snake-obs-mode split \
    --out results/snake_split.csv
run python bench/plot.py results/snake.csv results/snake_split.csv --out results/snake_obs_modes.png

step "5. Snake PPO training (10 min per run)"
for E in 4096 16384; do
  run nice python scripts/train.py --env snake --num-envs $E --cuda-graphs true \
      --snake-obs-mode split --learning-rate 2.5e-4 --anneal-lr false \
      --total-steps 100000000000 --time-limit-s 600 --stop-on-solve false --log-every 5 \
      --log-path results/snake_train_E$E.jsonl --quiet true
done
run python scripts/plot_curves.py results/snake_train_E*.jsonl --out results/snake_curves.png

step "6. Nsight Systems (optional)"
if command -v nsys >/dev/null; then
  run bash scripts/profile_nsys.sh warpenv 4096
  run bash scripts/profile_nsys.sh gym 4096
else
  echo "nsys not installed; skipping (phase timers in the CSVs cover the breakdown)"
fi

step "done"
