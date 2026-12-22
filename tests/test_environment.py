"""Phase 0 tests: the project imports and PyTorch runs."""

import pathlib

import pytest
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_configs_are_valid_yaml():
    """Each YAML file in configs/ must load without error."""
    config_files = list((PROJECT_ROOT / "configs").glob("*.yaml"))
    assert len(config_files) > 0
    for config_file in config_files:
        with open(config_file, "r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
        assert content is not None


def test_target_is_nq_mbo():
    """The market decision is recorded in the config."""
    with open(PROJECT_ROOT / "configs" / "universe.yaml", "r", encoding="utf-8") as handle:
        universe = yaml.safe_load(handle)
    targets = universe["targets"]
    assert targets[0]["symbol"] == "NQ"
    assert targets[1]["symbol"] == "ES"
    for target in targets:
        assert target["schema"] == "mbo"


def test_torch_runs_on_mps():
    """A tensor must be computable on the Apple GPU."""
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available (not an Apple Silicon machine)")
    tensor = torch.ones(3, device="mps") * 2
    assert tensor.sum().item() == 6.0
