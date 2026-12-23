"""The transformer code must not load LightGBM or scikit-learn: see tests/test_torch_in_own_process.py."""

import sys

import pytest

pytest.importorskip("torch")

import src.training.speed_report  # noqa: E402, F401
import src.training.speed_test  # noqa: E402, F401


def test_no_other_parallel_library_is_loaded():
    """Each of them brings its own copy of OpenMP."""
    assert "lightgbm" not in sys.modules
    assert "sklearn" not in sys.modules
