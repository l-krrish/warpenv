#!/usr/bin/env bash
# For machines with no system CUDA toolkit (e.g. CSC tiramisu): install nvcc from pip
# into the active venv and point CUDA_HOME at it. Run with `source`, inside the venv:
#   source scripts/setup_pip_cuda.sh
# Needs a CUDA 13 PyTorch build (the default PyPI torch); the cu12 nvcc wheels lack nvcc.
cu=$(python -c "import torch; print(torch.version.cuda or '')")
case "$cu" in
  13.*) ;;
  *) echo "torch reports CUDA '$cu'; this script expects a CUDA 13 build"; return 1 2>/dev/null || exit 1 ;;
esac
# nvcc must match the CUDA runtime headers torch pulled in (e.g. 13.2), or CCCL's
# "CUDA compiler and CUDA toolkit headers are incompatible" check fails.
rt=$(python -c "import importlib.metadata as m; print('.'.join(m.version('nvidia-cuda-runtime').split('.')[:2]))")
echo "torch's CUDA runtime: $rt -> installing nvcc $rt.*"
pip install --no-cache-dir -q "nvidia-cuda-nvcc==$rt.*" "nvidia-nvvm==$rt.*" "nvidia-cuda-crt==$rt.*"
export CUDA_HOME=$(python -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu13'))")
chmod +x "$CUDA_HOME"/bin/* "$CUDA_HOME"/nvvm/bin/* 2>/dev/null || true
[ -e "$CUDA_HOME/lib/libcudart.so" ] || ln -s "$(ls "$CUDA_HOME"/lib/libcudart.so.* | head -1)" "$CUDA_HOME/lib/libcudart.so"
export PATH="$CUDA_HOME/bin:$PATH"
# Persist for future `source .../activate`.
act="$VIRTUAL_ENV/bin/activate"
[ -n "$VIRTUAL_ENV" ] && [ -f "$act" ] && ! grep -q "warpenv CUDA_HOME" "$act" && cat >> "$act" <<EOF
# warpenv CUDA_HOME
export CUDA_HOME="$CUDA_HOME"
export PATH="\$CUDA_HOME/bin:\$PATH"
EOF
nvcc --version | tail -1
echo "CUDA_HOME=$CUDA_HOME"
