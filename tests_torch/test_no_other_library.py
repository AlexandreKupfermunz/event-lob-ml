"""The transformer code must not load LightGBM or scikit-learn: see tests/test_torch_in_own_process.py."""

import sys

import pytest

pytest.importorskip("torch")

import src.continual.experiment  # noqa: E402, F401
import src.continual.price_experiment  # noqa: E402, F401
import src.continual.same_day_experiment  # noqa: E402, F401
import src.evaluation.continual_report  # noqa: E402, F401
import src.evaluation.pretraining_report  # noqa: E402, F401
import src.evaluation.same_day_report  # noqa: E402, F401
import src.training.finetuning_run  # noqa: E402, F401
import src.training.memory_check  # noqa: E402, F401
import src.training.pretraining_results  # noqa: E402, F401
import src.training.price_check  # noqa: E402, F401
import src.training.price_finetuning  # noqa: E402, F401
import src.training.reference_run  # noqa: E402, F401
import src.training.speed_report  # noqa: E402, F401
import src.training.speed_test  # noqa: E402, F401
import src.training.state_vectors  # noqa: E402, F401


def test_no_other_parallel_library_is_loaded():
    """Each of them brings its own copy of OpenMP."""
    assert "lightgbm" not in sys.modules
    assert "sklearn" not in sys.modules
