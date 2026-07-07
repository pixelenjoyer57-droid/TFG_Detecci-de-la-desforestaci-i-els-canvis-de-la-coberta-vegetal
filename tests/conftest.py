"""Pytest configuration: put the project root on the path and register markers."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS_DIR = os.path.join(ROOT, "models")
BITEMPORAL_CKPT = os.path.join(MODELS_DIR, "bitemporal_phase2_best.pth")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: integration tests that use the real data/checkpoints")


def have_data() -> bool:
    """True if at least one training subset has downloaded patches."""
    from src import config
    return any((config.subset_path(n) / "images").is_dir()
               and any((config.subset_path(n) / "images").glob("*.tif"))
               for n in config.SUBSET_META)


@pytest.fixture(scope="session")
def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
