"""Tests of the vocabulary fitted on several weeks: groups to keep, choice of the weeks, report."""

import copy
import pathlib

import numpy as np
import pytest
import yaml

from src.pipeline.vocabulary_fit import complete_config, fit_on_weeks
from src.pipeline.week_choice import TRAINING, choose_weeks, list_paths
from src.tokenizer import groups
from src.tokenizer.vocabulary import VocabularyBuilder, load_vocabulary, save_vocabulary
from src.tokenizer.vocabulary_report import build_report, group_shares
from tests.test_tokenizer import CONFIG, build_example_vocabulary, write_example

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
WEEKS = yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8"))
PIPELINE = yaml.safe_load((PROJECT_ROOT / "configs/pipeline.yaml").read_text(encoding="utf-8"))
V2 = yaml.safe_load((PROJECT_ROOT / "configs/tokenizer/nq_es_v2.yaml").read_text(encoding="utf-8"))
SIZE_CONFIG = {
    "version": "test", "training_sessions": [], "min_group_share": 0.1, "markets": [{"name": "NQ"}],
    "candidate_bounds": {"size": {"per_market": True, "bounds": [1, 2]}},
}


def add_week(builder, sizes):
    """One week with only sizes."""
    market = np.zeros(len(sizes), dtype=np.int64)
    builder.add_messages(market)
    builder.add_field("size", np.array(sizes), market)
    builder.close_week()


def test_one_week_is_enough_to_keep_a_group():
    """Size 3: 12% of a small week, 2% of a large one. Kept, although the mean is 7% and the limit 10%."""
    small_week = [1] * 44 + [2] * 44 + [3] * 12
    large_week = [1] * 490 + [2] * 490 + [3] * 20
    builder = VocabularyBuilder(SIZE_CONFIG)
    add_week(builder, small_week)
    add_week(builder, large_week)
    np.testing.assert_allclose(builder.candidate_shares("size", "NQ"), [[0.44, 0.44, 0.12], [0.49, 0.49, 0.02]])
    assert fit_size_bounds(builder) == [1, 2]
    together = VocabularyBuilder(SIZE_CONFIG)
    add_week(together, small_week + large_week)
    assert fit_size_bounds(together) == [1]


def test_merging_looks_at_one_week_at_a_time():
    """The two small groups are never large in the same week: 6 + 1 and 1 + 6 give 7, not 12."""
    assert groups.merge_small_groups([0, 1, 2], [[50, 6, 1, 43], [50, 1, 6, 43]], 7) == [0, 2]
    assert groups.merge_small_groups([0, 1, 2], [[50, 6, 1, 43], [50, 1, 6, 43]], 8) == [0]
    # Two sides: the group of +/-1 or more has 4 + 4 in its best week.
    assert groups.merge_mirrored_groups([0], [[4, 92, 4], [1, 98, 1]], 4) == [0]
    assert groups.merge_mirrored_groups([0], [[4, 92, 4], [1, 98, 1]], 5) == []


def fit_size_bounds(builder):
    """Final bounds of the size."""
    return builder._fit_bounds("size", "NQ")


def test_a_week_without_message_is_a_mistake():
    builder = VocabularyBuilder(SIZE_CONFIG)
    builder.add_field("size", np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="No message"):
        builder.close_week()


def make_merged_week(paths, count):
    """Empty merged files: only their names are read."""
    for path in paths.session_files(paths.merged_folder())[:count]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def test_only_training_weeks_and_all_of_them(tmp_path):
    all_paths = list_paths(WEEKS, PIPELINE, tmp_path, TRAINING)
    assert [paths.week.name for paths in all_paths] == [
        "2025-02-02", "2025-03-23", "2025-05-11", "2025-07-06", "2025-08-17", "2025-10-05", "2025-11-30",
        "2026-01-11", "2026-03-01"]
    with pytest.raises(FileNotFoundError, match="No training week"):
        choose_weeks(all_paths, True)
    make_merged_week(all_paths[0], 5)
    make_merged_week(all_paths[7], 5)
    with pytest.raises(FileNotFoundError, match="2025-03-23.*--draft"):
        choose_weeks(all_paths, False)
    chosen = choose_weeks(all_paths, True)
    config = complete_config(V2, chosen, True)
    assert config["version"] == "v2_draft" and config["training_weeks"] == ["2025-02-02", "2026-01-11"]
    assert len(config["training_sessions"]) == 10 and config["training_sessions"][5] == "2026-01-12"
    assert complete_config(V2, chosen, False)["version"] == "v2"
    make_merged_week(all_paths[1], 3)
    with pytest.raises(FileNotFoundError, match="not complete: 3"):
        choose_weeks(all_paths, True)


def test_a_draft_can_be_replaced(tmp_path):
    vocabulary = build_example_vocabulary(write_example(tmp_path))
    path = tmp_path / "vocabulary.json"
    save_vocabulary(vocabulary, path)
    vocabulary.content["min_group_share"] = 0.5
    save_vocabulary(vocabulary, path, may_replace=True)
    assert load_vocabulary(path).content["min_group_share"] == 0.5


def test_report_of_two_equal_weeks(tmp_path, monkeypatch):
    """The same small session every day: same bounds as one session, and the shares of a table are right."""
    session = write_example(tmp_path)
    monkeypatch.setattr("src.tokenizer.token_run.load_session", lambda config, name, root: session)
    all_paths = list_paths(WEEKS, PIPELINE, tmp_path, TRAINING)[:2]
    config = complete_config(copy.deepcopy(CONFIG), all_paths, True)
    vocabulary, builder = fit_on_weeks(config, all_paths)
    one_session = build_example_vocabulary(session)
    assert vocabulary.fields == one_session.fields
    # Sizes of NQ: 2, 5, 3, 3, 2, 6 and one N without size. Groups: 1, 2, 3 to 5, 6 or more.
    table = vocabulary.fields["size"]["tables"][0]
    np.testing.assert_allclose(group_shares(builder, "size", table), [[0, 2 / 7, 3 / 7, 1 / 7]] * 2)
    text = build_report(vocabulary, builder, one_session)
    assert "No change." in text and "| from 3 to 5 | 4 | 42.86% | 42.86% | 42.86% |" in text


def test_v2_has_the_candidates_of_v1_and_two_more():
    v1 = yaml.safe_load((PROJECT_ROOT / "configs/tokenizer/nq_es_v1.yaml").read_text(encoding="utf-8"))
    old = v1["candidate_bounds"]
    new = copy.deepcopy(V2["candidate_bounds"])
    assert set(new["orders_ahead"]["bounds"]) - set(old["orders_ahead"]["bounds"]) == {75, 150}
    new["orders_ahead"] = old["orders_ahead"]
    assert new == old and V2["min_group_share"] == v1["min_group_share"]
