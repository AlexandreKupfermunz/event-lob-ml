"""Triple barrier labels of the training and validation weeks, and a report.

Usage:
    uv run python scripts/build_week_labels.py configs/labels/weeks_v2.yaml
    uv run python scripts/build_week_labels.py configs/labels/weeks_v2.yaml --draft

Run `run_week.py` on the weeks first. Without --draft, all the training weeks must be here.
--draft  uses the training weeks that are here. The version is called v2_draft, and can be replaced.
         A draft is only a test: never use it for a real training.
The final test is never read. It uses no network and costs nothing.
"""

import argparse
import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.labels.day_shape import describe_shapes, load_profiles, save_shapes  # noqa: E402
from src.labels.week_label_report import build_report  # noqa: E402
from src.pipeline.week_choice import TRAINING, VALIDATION, choose_weeks, is_merged, list_paths  # noqa: E402
from src.pipeline.week_labels import complete_config, fit_shapes, label_weeks  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_arguments():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="for example configs/labels/weeks_v2.yaml")
    parser.add_argument("--draft", action="store_true")
    return parser.parse_args()


def find_weeks(is_draft):
    """(training weeks, validation weeks that are here)."""
    weeks_config = load_yaml(PROJECT_ROOT / "configs" / "weeks.yaml")
    pipeline_config = load_yaml(PROJECT_ROOT / "configs" / "pipeline.yaml")
    training = choose_weeks(list_paths(weeks_config, pipeline_config, PROJECT_ROOT, TRAINING), is_draft)
    validation = []
    for paths in list_paths(weeks_config, pipeline_config, PROJECT_ROOT, VALIDATION):
        if is_merged(paths):
            validation.append(paths)
    return training, validation


def main():
    """Script entry point."""
    arguments = read_arguments()
    start_time = time.time()
    try:
        training, validation = find_weeks(arguments.draft)
    except FileNotFoundError as error:
        print("Stopped:", error)
        sys.exit(1)
    config = complete_config(load_yaml(arguments.config), training, arguments.draft)
    print("Labels", config["version"] + ", training weeks:", ", ".join(config["training_weeks"]), flush=True)
    shape_path = PROJECT_ROOT / "configs" / "labels" / ("day_shape_" + config["version"] + ".json")
    save_shapes(describe_shapes(config, fit_shapes(config, training)), shape_path, may_replace=arguments.draft)
    results = label_weeks(config, load_profiles(shape_path), training, validation)
    sessions_by_week = {paths.week.name: paths.week.session_names for paths in training}
    report_path = PROJECT_ROOT / "reports" / ("labels_" + config["version"] + ".md")
    report_path.write_text(build_report(results, sessions_by_week, [paths.week.name for paths in validation]),
                           encoding="utf-8")
    print("Shape of the day:", shape_path)
    print("Report:", report_path)
    print("Done in", round(time.time() - start_time), "seconds")


if __name__ == "__main__":
    main()
