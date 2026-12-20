#!/usr/bin/env bash
# Nsight Systems profile of a few steady-state PPO iterations (NVTX ranges: policy/env/gae/update).
#
#   bash scripts/profile_nsys.sh warpenv 4096
#   bash scripts/profile_nsys.sh gym 4096
#
# Only iterations START..STOP are captured (cudaProfilerApi), so JIT/cuBLAS warmup is excluded.
# If `nsys` isn't installed, the per-phase times in the JSONL logs (t_env, t_policy, ...) give
# the same breakdown at coarser grain.
set -euo pipefail
BACKEND=${1:-warpenv}
E=${2:-4096}
START=${START:-5}
STOP=${STOP:-10}
mkdir -p results/profiles
OUT=results/profiles/cartpole_${BACKEND}_E${E}

if ! command -v nsys >/dev/null; then
  echo "nsys not found; see https://developer.nvidia.com/nsight-systems" >&2
  exit 1
fi

nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=true -o "$OUT" \
  python scripts/train.py --env cartpole --backend "$BACKEND" --num-envs "$E" \
    --stop-on-solve false --total-steps $((E * 32 * (STOP + 2))) \
    --profile-iters "$START" "$STOP" --quiet true

nsys stats --report nvtx_sum --format csv --output "$OUT" "$OUT.nsys-rep" >/dev/null
echo "wrote $OUT.nsys-rep and ${OUT}_nvtx_sum.csv (open the .nsys-rep in the Nsight Systems GUI)"
