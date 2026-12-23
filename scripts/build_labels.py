"""Phase 5: triple barrier labels. Writes one label file per market and session, and a report.

Usage:
    uv run python scripts/build_labels.py configs/labels/nq_es_prototype_week.yaml

Run `build_book.py --write-states` first. It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.labels.label_report import build_report  # noqa: E402
from src.labels.label_run import LabelResults, add_session, find_state_sessions, fit_market_profile  # noqa: E402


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
    session_names = find_state_sessions(PROJECT_ROOT / config["markets"][0]["state_dir"])
    results = LabelResults(config, session_names)
    for market in config["markets"]:
        results.profiles[market["name"]] = fit_market_profile(config, market, PROJECT_ROOT)
        for session_name in session_names:
            start_time = time.time()
            row_count = add_session(results, market, session_name, PROJECT_ROOT)
            print(market["name"], session_name, "{:,}".format(row_count), "labels,",
                  round(time.time() - start_time, 1), "seconds", flush=True)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
