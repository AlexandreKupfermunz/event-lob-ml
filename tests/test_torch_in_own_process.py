"""Runs the PyTorch tests (tests_torch/) in their own process.

On macOS, PyTorch, scikit-learn and LightGBM each load their own copy of OpenMP (parallel computing).
Used together in one process, they can wait for each other forever. It happened on 2026-12-23.
So never train a transformer and a LightGBM model in the same script.
"""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
LONGEST_SECONDS = 180


def test_torch_tests_pass_in_their_own_process():
    """A blocked test becomes a failure after 3 minutes, instead of waiting forever."""
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is not installed")
    command = [sys.executable, "-m", "pytest", "-q", "tests_torch"]
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=LONGEST_SECONDS)
    assert result.returncode == 0, result.stdout + result.stderr
