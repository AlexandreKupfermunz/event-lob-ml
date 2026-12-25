"""Phase 3: rebuilds the L3 book of one market, checks it and writes a report.

Usage:
    uv run python scripts/build_book.py configs/book/nq_prototype_week.yaml
    uv run python scripts/build_book.py configs/book/nq_prototype_week.yaml --write-states

Without --write-states, only the report is written. With it, the book states and the queue
positions are written too (about 1.1 GB for NQ and 0.6 GB for ES, for the prototype week).
It uses no network and costs nothing.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.book import validation_report  # noqa: E402
from src.book.book_run import run_sessions  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    must_write = "--write-states" in sys.argv
    session_paths = sorted((PROJECT_ROOT / config["input_dir"]).glob("*.parquet"))
    if len(session_paths) == 0:
        print("No session file in", config["input_dir"], ": run phase 2 first.")
        sys.exit(1)

    results = run_sessions(config, session_paths, must_write, PROJECT_ROOT)
    problem_count = sum(len(result.problems()) for result in results)
    report = validation_report.build_report(config["symbol"], results, config["ofi_window_seconds"])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(report, encoding="utf-8")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Read the report before phase 4.")
        sys.exit(1)


if __name__ == "__main__":
    main()
