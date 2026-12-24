"""Phase 9: report of the fine-tuning. It can be run before the control is finished.

Usage:
    uv run python scripts/report_finetuning.py configs/models/nq_finetuning_report.yaml

Run `run_finetuning.py` first. No PyTorch in this script: on the Mac, it can block scikit-learn.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.finetuning_report import (  # noqa: E402
    build_finetuning_report, list_finished_models, load_round_result,
)


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    models = list_finished_models(config, PROJECT_ROOT)
    if config["deciding_comparisons"][0][0] not in [model["name"] for model in models]:
        print("The fine-tuned model is not finished: run run_finetuning.py first.")
        sys.exit(1)
    results = {}
    for test_config in config["tests"]:
        for round_config in config["rounds"]:
            key = (round_config["name"], test_config["horizon_seconds"])
            results[key] = load_round_result(config, round_config, key[1], models, PROJECT_ROOT)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_finetuning_report(config, results, models), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
