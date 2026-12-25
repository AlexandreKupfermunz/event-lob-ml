"""Phase 2: converts a raw Databento MBO file to Parquet, one file per CME session.

Usage:
    uv run --extra data python scripts/normalize_databento.py configs/normalization/nq_prototype_week.yaml
    uv run --extra data python scripts/normalize_databento.py configs/normalization/nq_prototype_week.yaml --overwrite

It uses no network and costs nothing. The raw file is only read.
"""

import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.normalization import quality_report  # noqa: E402
from src.normalization.normalize_run import load_yaml, normalize_file  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    config = load_yaml(sys.argv[1])
    output_dir = PROJECT_ROOT / config["output_dir"]
    existing_files = sorted(output_dir.glob("*.parquet"))
    if len(existing_files) > 0 and "--overwrite" not in sys.argv:
        print("Already done:", len(existing_files), "files in", output_dir)
        print("Add --overwrite to build them again.")
        return

    start_time = time.time()
    qualities, skipped_rows = normalize_file(config, PROJECT_ROOT)
    report = quality_report.build_report(config["symbol"], qualities, config["quality"], skipped_rows)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(report, encoding="utf-8")

    total_messages = 0
    problem_count = 0
    for quality in qualities:
        total_messages = total_messages + quality.counts["messages"]
        problem_count = problem_count + len(quality.problems())
        print(quality.session.session_date, "{:,}".format(quality.counts["messages"]), "messages", quality.problems())
    print("Total:", "{:,}".format(total_messages), "messages in", round(time.time() - start_time), "seconds")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Read the report before phase 3.")
        sys.exit(1)


if __name__ == "__main__":
    main()
