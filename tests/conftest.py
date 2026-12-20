import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import warpenv  # noqa: E402  (builds the extension once per session)

HAS_CUDA = torch.cuda.is_available() and warpenv.built_with_cuda()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: needs a GPU build")


def pytest_collection_modifyitems(config, items):
    if HAS_CUDA:
        return
    skip = pytest.mark.skip(reason="no CUDA build / GPU")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
