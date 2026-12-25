"""Merges NQ and ES into one stream per session, checks it and writes a report.

Usage:
    uv run python scripts/merge_streams.py configs/events/nq_es_prototype_week.yaml

Run `build_book.py --write-states` for each market first.
It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.events.merge_report import build_report  # noqa: E402
from src.events.merge_run import merge_session  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_session_names(config):
    """Lists the session files. Every market must have the same sessions."""
    names_by_market = []
    for market in config["markets"]:
        folder = PROJECT_ROOT / market["input_dir"] / "mbo"
        names_by_market.append(sorted(path.name for path in folder.glob("*.parquet")))
    for names in names_by_market:
        if names != names_by_market[0]:
            raise ValueError("The markets do not have the same sessions")
    if len(names_by_market[0]) == 0:
        raise ValueError("No session file: run phase 2 first")
    return names_by_market[0]


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    summaries = []
    problem_count = 0
    for session_name in find_session_names(config):
        start_time = time.time()
        summary = merge_session(config, session_name, PROJECT_ROOT)
        summaries.append(summary)
        problem_count = problem_count + summary.checks.problem_count()
        print(summary.session_date, "{:,}".format(summary.checks.row_count), "rows,",
              round(summary.megabytes), "MB,", round(time.time() - start_time), "seconds, problems:",
              summary.checks.problem_count(), flush=True)

    symbols = [market["symbol"] for market in config["markets"]]
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(symbols, summaries), encoding="utf-8")
    print("Total:", "{:,}".format(sum(item.checks.row_count for item in summaries)), "rows")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Do not use these files.")
        sys.exit(1)


if __name__ == "__main__":
    main()
