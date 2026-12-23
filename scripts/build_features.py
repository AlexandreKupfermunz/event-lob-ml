"""Phase 6: classic features. Writes one feature file per session, and a report that describes them.

Usage:
    uv run python scripts/build_features.py configs/features/nq_prototype_week.yaml

Run `build_book.py --write-states` and `merge_streams.py` first. It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.eda_run import find_sessions  # noqa: E402
from src.features.feature_report import build_report  # noqa: E402
from src.features.feature_run import run_session  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    columns_by_session = {}
    for session_name in find_sessions(PROJECT_ROOT / config["merged_dir"]):
        start_time = time.time()
        columns = run_session(config, session_name, PROJECT_ROOT)
        columns_by_session[session_name] = columns
        print(session_name, "{:,}".format(len(columns["decision_ts_ns"])), "rows,", len(columns), "columns,",
              round(time.time() - start_time, 1), "seconds", flush=True)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, columns_by_session), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
