"""Tests of the weeks and of the whole pipeline of one week, on a very small market. No real data."""

import pathlib

import numpy as np
import pytest
import yaml

from src.calendars.contracts import fill_contracts
from src.calendars.weeks import expand_training_weeks, find_week
from src.normalization import databento_mbo
from src.pipeline import week_run
from src.pipeline.week_run import FailedCheck, WeekRun
from src.tokenizer.token_file import open_session
from tests.test_databento_mbo import LAST, SNAPSHOT, make_rows

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
WEEKS = yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8"))
VOCABULARY = "configs/tokenizer/vocabulary_v1.json"


def make_snapshot(start, sequence):
    """The book: one bid and one ask."""
    return make_rows([
        (b"R", b"N", 0, None, 0, SNAPSHOT, 0),
        (b"A", b"B", 1, 100.0, 5, SNAPSHOT, sequence),
        (b"A", b"A", 2, 100.5, 5, SNAPSHOT | LAST, sequence),
    ], start=start)


def make_raw_week(week):
    """A good Sunday snapshot, then in each session 40 orders that are added, then cancelled."""
    blocks = [make_snapshot(week.name + "T13:00:00+00:00", 1)]
    sequence = 2
    for session_name in week.session_names:
        messages = []
        for number in range(40):
            order_id = 1000 + sequence
            messages.append((b"A", b"B", order_id, 99.75, 1, LAST, sequence))
            messages.append((b"C", b"B", order_id, 99.75, 1, LAST, sequence + 1))
            sequence = sequence + 2
        blocks.append(make_rows(messages, start=session_name + "T15:00:00+00:00"))
    return np.concatenate(blocks)


@pytest.fixture
def small_week(tmp_path, monkeypatch):
    """A repo in a temporary folder, with the raw files of the week of 2025-03-23."""
    for name in ["configs/universe.yaml", "configs/known_data_problems.yaml", VOCABULARY]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text((PROJECT_ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")
    config = yaml.safe_load((PROJECT_ROOT / "configs/pipeline.yaml").read_text(encoding="utf-8"))
    week = find_week(WEEKS, "2025-03-23")
    for contract in week.contracts.values():
        for schema in ["mbo", "definition"]:
            path = tmp_path / config["raw_dir"] / schema / contract / "20250323T0000_20250328T2130.dbn.zst"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"raw")
    monkeypatch.setattr(databento_mbo, "read_definition", lambda path: (0.25, 7))
    monkeypatch.setattr(databento_mbo, "read_mbo_blocks", lambda path, chunk_rows: iter([make_raw_week(week)]))
    return config, week, tmp_path


def list_starts(capsys):
    """Names of the stages that did some work."""
    return [line.split(":")[0] for line in capsys.readouterr().out.splitlines() if line.endswith(": starts")]


def test_the_week_and_its_contracts():
    """The sessions, the contracts and the folders come from the date."""
    week = find_week(WEEKS, "2025-03-23")
    assert week.contracts == {"NQ": "NQM5", "ES": "ESM5"}
    assert week.session_names == ["2025-03-24", "2025-03-25", "2025-03-26", "2025-03-27", "2025-03-28"]
    assert fill_contracts("tokens/{contracts}/v2", "2025-03-24") == "tokens/NQM5_ESM5/v2"
    assert fill_contracts("tokens/{contracts}/v2", "2025-02-07") == "tokens/NQH5_ESH5/v2"
    assert fill_contracts("tokens/NQH5_ESH5/v1", "2025-03-24") == "tokens/NQH5_ESH5/v1"
    with pytest.raises(ValueError):
        find_week(WEEKS, "2025-03-30")


def test_training_weeks_become_sessions():
    """And a list of sessions does not change."""
    config = expand_training_weeks({"training_weeks": ["2025-02-02", "2025-03-23"], "seed": 1})
    assert config["training"][:2] == ["2025-02-03", "2025-02-04"]
    assert len(config["training"]) == 10
    assert "training_weeks" not in config
    assert expand_training_weeks({"training": ["2025-02-03"]}) == {"training": ["2025-02-03"]}


def test_a_whole_week_then_nothing_twice(small_week, capsys):
    """All the files are there, the tokens are found by their date, and a second run does nothing."""
    config, week, root = small_week
    WeekRun(config, week, root).run()
    stages = ["normalize_NQM5", "normalize_ESM5", "book_NQM5", "book_ESM5", "merge", "tokens_v1"]
    assert list_starts(capsys) == stages
    for session_name in week.session_names:
        tokens, _ = open_session(root / "data/tokens/CME/{contracts}/v1", session_name, root / VOCABULARY)
        assert len(tokens) == 1 + 2 * 80
    assert list(root.rglob("*.partial")) == []
    WeekRun(config, week, root).run()
    assert list_starts(capsys) == []

    # A missing file: this stage again. An older stage done again: all the next ones too.
    (root / "data/tokens/CME/NQM5_ESM5/v1/2025-03-25.times.npy").unlink()
    WeekRun(config, week, root).run()
    assert list_starts(capsys) == ["tokens_v1"]
    config["normalization"]["quality"]["silence_seconds"] = 20
    WeekRun(config, week, root).run()
    assert list_starts(capsys) == stages


def test_a_stopped_run_goes_on(small_week, capsys, monkeypatch):
    """Stopped after 2 sessions of the book of ES: the complete stages are not done again, this one is."""
    config, week, root = small_week
    normal_run = week_run.run_sessions

    def stop_for_es(settings, session_paths, *arguments):
        if settings["symbol"] == "ESM5":
            normal_run(settings, session_paths[:2], *arguments)
            raise KeyboardInterrupt
        return normal_run(settings, session_paths, *arguments)

    monkeypatch.setattr(week_run, "run_sessions", stop_for_es)
    with pytest.raises(KeyboardInterrupt):
        WeekRun(config, week, root).run()
    assert len(list((root / "data/interim/CME/ESM5/book_state").glob("*.parquet"))) == 2
    capsys.readouterr()
    monkeypatch.setattr(week_run, "run_sessions", normal_run)
    WeekRun(config, week, root).run()
    assert list_starts(capsys) == ["book_ESM5", "merge", "tokens_v1"]


def test_files_of_another_script_are_not_replaced(small_week):
    """Only with the option."""
    config, week, root = small_week
    old_file = root / "data/interim/CME/NQM5/mbo/2025-03-24.parquet"
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        WeekRun(config, week, root).run()
    assert old_file.read_bytes() == b"old"
    WeekRun(config, week, root, may_overwrite=True).run()
    assert old_file.read_bytes() != b"old"


def test_a_failed_check_stops_the_week(small_week, monkeypatch, capsys):
    """A missing session: the report is written, and no book is built."""
    config, week, root = small_week
    rows = make_raw_week(week)
    monkeypatch.setattr(databento_mbo, "read_mbo_blocks", lambda path, chunk_rows: iter([rows[:-80]]))
    with pytest.raises(FailedCheck, match="sessions found"):
        WeekRun(config, week, root).run()
    assert (root / "reports/weeks/2025-03-23/quality_NQM5.md").exists()
    assert list_starts(capsys) == ["normalize_NQM5"]


def test_the_final_test_stays_closed(small_week):
    """No run before phase 11."""
    config, _, root = small_week
    with pytest.raises(ValueError, match="final test"):
        WeekRun(config, find_week(WEEKS, "2026-07-26"), root)
