"""Writes the 10 levels of the book of each session, ready for the transformer.

Usage:
    uv run python scripts/build_books.py configs/training/weeks_nq_book.yaml
    uv run python scripts/build_books.py configs/training/weeks_nq_book.yaml --first-only

A session already written is not written again. About 56 GB for the 55 sessions of the config.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.pipeline.book_files import write_books  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = expand_training_weeks(yaml.safe_load(handle))
    session_names = config["training"] + config["validation_days"]
    if "--first-only" in sys.argv[2:]:
        session_names = session_names[:1]
    write_books(config, session_names, PROJECT_ROOT)


if __name__ == "__main__":
    main()
