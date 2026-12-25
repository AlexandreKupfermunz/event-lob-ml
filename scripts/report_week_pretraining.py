"""Compares the long trainings, and chooses the number of passes with the rule of the journal.

Usage:
    uv run python scripts/report_week_pretraining.py configs/training/weeks_nq_2passes.yaml configs/training/weeks_nq_4passes.yaml

It can be run with one config only. A training that is not finished and completely measured is refused.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.evaluation.week_pretraining_report import build_report, mean_loss  # noqa: E402
from src.training.complete_validation import find_folder, load_best, read_complete_days  # noqa: E402
from src.training.pretraining_run import LAST_FILE, load_file  # noqa: E402


def read_training(config):
    """What the report needs from one training."""
    size_name = config["sizes"][0]["name"]
    last = load_file(find_folder(config, size_name, PROJECT_ROOT) / LAST_FILE)
    tables = read_complete_days(config, size_name, PROJECT_ROOT)
    if not last["is_finished"] or len(tables) < len(config["validation_days"]):
        print("Not finished: run pretrain.py again with", config["checkpoint_dir"])
        sys.exit(1)
    return {"tables": tables, "history": last["history"], "passes": config["most_passes"],
            "step": load_best(config, size_name, PROJECT_ROOT)["step"]}


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    results = {}
    for config_path in sys.argv[1:]:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = expand_training_weeks(yaml.safe_load(handle))
        name = pathlib.Path(config["checkpoint_dir"]).name
        results[name] = read_training(config)
        print("{}: {:.3f} bits, mean of the days".format(name, mean_loss(results[name]["tables"])))
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
