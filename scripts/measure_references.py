"""Phase 8: measures the simple references that the transformer must beat, and writes the report.

Usage:
    uv run python scripts/measure_references.py configs/training/references.yaml

Run `build_tokens.py` first. It uses no network and no GPU.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.reference_report import build_report  # noqa: E402
from src.training.reference_run import count_references, measure_references  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results = {}
    for stream_name in config["streams"]:
        start_time = time.time()
        models = count_references(config, stream_name, PROJECT_ROOT)
        results[stream_name] = {}
        for session_name in config["training"] + [config["validation"]]:
            results[stream_name][session_name] = measure_references(
                config, models, session_name, stream_name, PROJECT_ROOT)
        print(stream_name, round(time.time() - start_time), "seconds", flush=True)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
