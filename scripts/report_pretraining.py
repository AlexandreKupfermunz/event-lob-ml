"""Phase 8: writes the report of the pre-training. It can be run before all the sizes are trained.

Usage:
    uv run python scripts/report_pretraining.py configs/training/pretraining.yaml
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.evaluation.pretraining_report import build_report, describe_choice  # noqa: E402
from src.training.pretraining_results import read_result  # noqa: E402
from src.training.reference_run import count_references, measure_references  # noqa: E402


def measure_best_reference(config):
    """The best reference, counted on the same training days and measured on the same validation day."""
    with open(PROJECT_ROOT / config["references_path"], "r", encoding="utf-8") as handle:
        references_config = yaml.safe_load(handle)
    for name in ["vocabulary_path", "tokens_dir", "training", "windows"]:
        references_config[name] = config[name]
    references_config["models"] = [model for model in references_config["models"]
                                   if model["name"] == config["best_reference"]]
    models = count_references(references_config, config["stream"], PROJECT_ROOT)
    losses = measure_references(references_config, models, config["validation"], config["stream"], PROJECT_ROOT)
    return losses[config["best_reference"]]


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = expand_training_weeks(yaml.safe_load(handle))
    results = {}
    for size in config["sizes"]:
        result = read_result(config, size["name"], PROJECT_ROOT)
        if result is not None:
            results[size["name"]] = result
    if len(results) == 0:
        print("No model is trained yet: run pretrain.py first.")
        sys.exit(1)
    reference = measure_best_reference(config)
    for size_name, result in results.items():
        if result["table"].message_count() != reference.message_count():
            raise ValueError("The transformer and the reference are not measured on the same messages: " + size_name)
        print("{:7s} {:.3f} bits, reference {:.3f} bits".format(
            size_name, result["table"].total(), reference.total()))
    print(describe_choice(config, results))
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results, reference), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
