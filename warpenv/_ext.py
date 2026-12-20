"""JIT-builds the C++/CUDA extension on first import (cached under ~/.cache/torch_extensions).

The CUDA kernels are compiled when torch sees a GPU and a CUDA toolkit; otherwise
you get a CPU-only build (same env code, OpenMP loop). Set WARPENV_FORCE_CPU=1 to
skip CUDA, and TORCH_CUDA_ARCH_LIST to pick the arch (defaults to 12.0, the
RTX PRO 6000 Blackwell; needs CUDA 12.8+).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, load

_CSRC = Path(__file__).resolve().parent.parent / "csrc"


def _want_cuda() -> bool:
    if os.environ.get("WARPENV_FORCE_CPU") == "1":
        return False
    return torch.cuda.is_available() and CUDA_HOME is not None


def _build():
    with_cuda = _want_cuda()
    sources = [str(_CSRC / "ops.cpp")]
    cflags = ["-O3", "-fopenmp", "-ffp-contract=off"]
    cuda_flags = ["-O3", "--expt-relaxed-constexpr", "-lineinfo"]
    include_paths = [str(_CSRC)]
    if with_cuda:
        # CUDA 13 (incl. the pip-installed nvidia-cuda-nvcc toolkit) keeps CCCL headers here.
        cccl = Path(CUDA_HOME) / "include" / "cccl"
        if cccl.is_dir():
            include_paths.append(str(cccl))
        sources.append(str(_CSRC / "kernels.cu"))
        cflags.append("-DWARPENV_WITH_CUDA")
        cuda_flags.append("-DWARPENV_WITH_CUDA")
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    return load(
        name="warpenv_C" + ("_cuda" if with_cuda else "_cpu"),
        sources=sources,
        extra_include_paths=include_paths,
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_flags,
        extra_ldflags=["-fopenmp"],
        with_cuda=with_cuda,
        verbose=os.environ.get("WARPENV_VERBOSE_BUILD") == "1",
    )


C = _build()
