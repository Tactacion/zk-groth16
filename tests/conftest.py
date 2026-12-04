"""Shared loading helpers for the zk_monet unit tests.

``zk_monet/__init__.py`` imports every submodule, including ``stranded_encoding``,
which imports ``pysnark`` at module level. To test ``quantization.py`` without
pysnark installed, the modules under test are loaded directly from their files
instead of through the package ``__init__``. No application code is changed.
"""
import importlib.util
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1] / "zk_monet"


def load_module(name):
    """Load ``zk_monet/<name>.py`` as a standalone module."""
    spec = importlib.util.spec_from_file_location(f"zk_monet_{name}", PKG_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def quantization():
    return load_module("quantization")


@pytest.fixture(scope="session")
def stranded():
    # stranded_encoding imports pysnark.runtime at module level.
    pytest.importorskip("pysnark", reason="pysnark not installed (listed in requirements.txt)")
    return load_module("stranded_encoding")
