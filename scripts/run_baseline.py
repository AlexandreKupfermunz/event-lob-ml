"""Phase 6: trains a baseline on the 2 rounds, and writes the report.

Usage:
    uv run python scripts/run_baseline.py configs/models/nq_logistic.yaml
    uv run python scripts/run_baseline.py configs/models/nq_lightgbm.yaml

The second one is compared with the first one, so keep this order.
Run `build_features.py` and `build_labels.py` (both label configs) first.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.baseline_report import build_report  # noqa: E402
from src.training.baseline_run import read_predictions, run_round, write_predictions  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results = {}
    references = {}
    for test_config in config["tests"]:
        horizon = test_config["horizon_seconds"]
        for round_config in config["rounds"]:
            result = run_round(config, round_config, horizon, PROJECT_ROOT)
            results[(round_config["name"], horizon)] = result
            write_predictions(PROJECT_ROOT / config["predictions_dir"], round_config["name"], horizon, result)
            if "reference_predictions_dir" in config:
                references[(round_config["name"], horizon)] = read_predictions(
                    PROJECT_ROOT / config["reference_predictions_dir"], round_config["name"], horizon,
                    result.test.times_ns, config["versions"])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results, references), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
