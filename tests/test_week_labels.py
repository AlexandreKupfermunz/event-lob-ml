"""Tests of the labels of several weeks, on small book states made by hand."""

import datetime
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from src.calendars.cme_sessions import build_session
from src.labels.day_shape import describe_shapes, load_profiles, save_shapes
from src.labels.week_label_report import build_report
from src.pipeline.week_choice import TRAINING, VALIDATION, list_paths
from src.pipeline.week_labels import complete_config, describe_market, fit_shapes, label_weeks

SECOND = 1_000_000_000
STEP_SECONDS = 10
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
WEEKS = yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8"))
PIPELINE = yaml.safe_load((PROJECT_ROOT / "configs/pipeline.yaml").read_text(encoding="utf-8"))
REAL_CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/labels/weeks_v2.yaml").read_text(encoding="utf-8"))
BUSY_START = 14 * 3600             # 8:00 New York: from here, the moves are 3 times larger


def write_states(path, session_name, seed):
    """One quote every 10 seconds. The mid price moves by 1 tick, then by 3 ticks in the busy part."""
    session = build_session(datetime.date.fromisoformat(session_name))
    times = np.arange(session.open_ns, session.close_ns, STEP_SECONDS * SECOND)
    moves = np.random.default_rng(seed).choice([-1, 1], len(times))
    moves[times - session.open_ns >= BUSY_START * SECOND] *= 3
    bid = 80_000 + np.cumsum(moves)
    size = np.ones(len(times), dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"ts_recv_ns": times, "bid_price_0": bid, "bid_size_0": size,
                             "ask_price_0": bid + 1, "ask_size_0": size}), path)


@pytest.fixture
def small_weeks(tmp_path):
    """Two training weeks and one validation week. One decision every 10 minutes."""
    training = list_paths(WEEKS, PIPELINE, tmp_path, TRAINING)[:2]
    validation = list_paths(WEEKS, PIPELINE, tmp_path, VALIDATION)[:1]
    config = complete_config(dict(REAL_CONFIG, decision_interval_seconds=600), training, True)
    seed = 0
    for paths in training + validation:
        for market in config["markets"]:
            folder = describe_market(market, paths, config["version"])["state_dir"]
            for session_name in paths.week.session_names:
                write_states(tmp_path / folder / (session_name + ".parquet"), session_name, seed)
                seed = seed + 1
    return config, training, validation, tmp_path


def test_settings_are_those_of_phase_5():
    old = yaml.safe_load((PROJECT_ROOT / "configs/labels/nq_es_prototype_week.yaml").read_text(encoding="utf-8"))
    for name in ["decision_interval_seconds", "barrier_multiples", "volatility", "windows", "report_windows"]:
        assert REAL_CONFIG[name] == old[name]
    for new_market, old_market in zip(REAL_CONFIG["markets"], old["markets"]):
        assert new_market == {name: old_market[name] for name in new_market}


def test_the_final_test_is_never_listed(tmp_path):
    names = [paths.week.name for role in [TRAINING, VALIDATION] for paths in list_paths(WEEKS, PIPELINE, tmp_path, role)]
    final = [week["sunday"] for week in WEEKS["weeks"] if week["role"] == "final test"]
    assert len(names) == 11 and len(final) == 3
    assert set(names).isdisjoint(final)


def test_shape_then_labels_of_two_contracts(small_weeks):
    """The shape finds the busy part. Each week has its own contract, and all of them have the same shape."""
    config, training, validation, root = small_weeks
    profiles = fit_shapes(config, training)
    shape = profiles["NQ"].shape
    assert shape[-2] / shape[0] == pytest.approx(9.0)            # moves 3 times larger = squares 9 times larger
    results = label_weeks(config, profiles, training, validation)
    for contract, session_name in [("NQH5", "2025-02-03"), ("NQM5", "2025-03-24"), ("NQM6", "2026-04-20")]:
        path = root / "data/interim/CME" / contract / "labels_v2_draft" / (session_name + ".parquet")
        metadata = pq.read_schema(path).metadata
        assert json.loads(metadata[b"training_sessions"]) == config["training_sessions"]
        assert json.loads(metadata[b"profile"]) == shape.tolist()
        assert metadata[b"symbol"].decode() == contract

    # Report: the validation week is only in the table of the expected moves.
    sessions = {paths.week.name: paths.week.session_names for paths in training}
    text = build_report(results, sessions, [paths.week.name for paths in validation])
    assert "Labelled with the same shape: 2026-04-19" in text
    assert "| Horizon | 2025-02-02 | 2025-03-23 |" in text
    assert results.calibration.ratio(("NQ", False, "09:30-10:30", "with")) > 0


def test_a_draft_without_new_week_has_a_report(small_weeks):
    """The columns of the new sessions are empty."""
    config, training, _, _ = small_weeks
    results = label_weeks(config, fit_shapes(config, training), training, [])
    text = build_report(results, {paths.week.name: paths.week.session_names for paths in training}, [])
    assert "| 18:00-03:00 | n/a | n/a |" in text


def test_a_real_shape_is_never_replaced(small_weeks, tmp_path):
    config, training, _, _ = small_weeks
    profiles = fit_shapes(config, training)
    content = describe_shapes(config, profiles)
    path = tmp_path / "shape.json"
    save_shapes(content, path, may_replace=False)
    save_shapes(content, path, may_replace=False)
    assert load_profiles(path)["ES"].shape.tolist() == profiles["ES"].shape.tolist()
    other = dict(content, training_weeks=["2025-02-02"])
    with pytest.raises(ValueError, match="change the version"):
        save_shapes(other, path, may_replace=False)
    save_shapes(other, path, may_replace=True)
    assert json.loads(path.read_text(encoding="utf-8")) == other
