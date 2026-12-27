"""Compares the pre-training with the book and the one without, with the rule of the journal.

Usage:
    uv run python scripts/report_book_pretraining.py configs/training/weeks_nq_book.yaml

A training that is not finished and completely measured is refused.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.evaluation.book_pretraining_report import build_report, judge_book  # noqa: E402
from src.training.complete_validation import find_folder, read_complete_days  # noqa: E402
from src.training.pretraining_run import LAST_FILE, load_file  # noqa: E402


def load_config(path):
    """Reads a training config."""
    with open(path, "r", encoding="utf-8") as handle:
        return expand_training_weeks(yaml.safe_load(handle))


def read_training(config):
    """Tables of every validation day, and history of the training."""
    size_name = config["sizes"][0]["name"]
    last = load_file(find_folder(config, size_name, PROJECT_ROOT) / LAST_FILE)
    tables = read_complete_days(config, size_name, PROJECT_ROOT)
    if not last["is_finished"] or len(tables) < len(config["validation_days"]):
        print("Not finished: run pretrain.py again with", config["checkpoint_dir"])
        sys.exit(1)
    return tables, last["history"]


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_config(sys.argv[1])
    with_book, history = read_training(config)
    without_book, _ = read_training(load_config(PROJECT_ROOT / config["book_choice"]["without_book"]))
    print(judge_book(with_book, without_book, config["book_choice"]["smallest_gain_bits"])[1])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, with_book, without_book, history), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
