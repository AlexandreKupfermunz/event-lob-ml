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
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.book import messages, observers, validation_report  # noqa: E402
from src.book.ofi_check import OfiCheckObserver  # noqa: E402
from src.book.replay import BookReplay  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_file_observers(config, session_path):
    """Creates the observers that write the states and the queue positions of one session."""
    metadata = messages.read_session_metadata(session_path)
    file_metadata = {}
    for name, value in metadata.items():
        file_metadata[name] = str(value)
    state_path = PROJECT_ROOT / config["state_dir"] / session_path.name
    queue_path = PROJECT_ROOT / config["queue_dir"] / session_path.name
    return [
        observers.BookStateObserver(state_path, config["depth"], file_metadata),
        observers.QueueObserver(queue_path, file_metadata),
    ]


def run_session(replay, config, session_path, must_write):
    """Replays one session. Returns its SessionResult."""
    metadata = messages.read_session_metadata(session_path)
    ofi_check = OfiCheckObserver(metadata["open_ns"], config["ofi_window_seconds"])
    session_observers = [ofi_check]
    if must_write:
        session_observers.extend(build_file_observers(config, session_path))
    checks = replay.run_session(session_path, session_observers)
    for observer in session_observers:
        observer.finish()
    return validation_report.SessionResult(metadata, checks, ofi_check.results())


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

    replay = BookReplay(config["depth"], config["block_rows"])
    results = []
    problem_count = 0
    for session_path in session_paths:
        start_time = time.time()
        result = run_session(replay, config, session_path, must_write)
        results.append(result)
        problem_count = problem_count + len(result.problems())
        seconds = round(time.time() - start_time)
        print(result.session_date, "{:,}".format(result.checks.counts["events"]), "events,",
              seconds, "seconds, problems:", result.problems(), flush=True)

    report = validation_report.build_report(config["symbol"], results, config["ofi_window_seconds"])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(report, encoding="utf-8")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Read the report before phase 4.")
        sys.exit(1)


if __name__ == "__main__":
    main()
