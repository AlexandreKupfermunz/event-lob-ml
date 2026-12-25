"""Fits the vocabulary on the training weeks, and writes a report.

A group is kept if it is large enough in at least one week.

Usage:
    uv run python scripts/fit_vocabulary.py configs/tokenizer/nq_es_v2.yaml
    uv run python scripts/fit_vocabulary.py configs/tokenizer/nq_es_v2.yaml --draft

Run `run_week.py` on the weeks first. Without --draft, all the training weeks must be here.
--draft  uses the weeks that are here. The version is called v2_draft, and can be replaced.
         A draft is only a test: never use it for a real training.
It writes no token, uses no network and costs nothing.
"""

import argparse
import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.vocabulary_fit import complete_config, fit_on_weeks  # noqa: E402
from src.pipeline.week_choice import TRAINING, choose_weeks, list_paths  # noqa: E402
from src.tokenizer.vocabulary import load_vocabulary, save_vocabulary  # noqa: E402
from src.tokenizer.vocabulary_report import build_report  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_arguments():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="for example configs/tokenizer/nq_es_v2.yaml")
    parser.add_argument("--draft", action="store_true")
    return parser.parse_args()


def main():
    """Script entry point."""
    arguments = read_arguments()
    start_time = time.time()
    all_paths = list_paths(load_yaml(PROJECT_ROOT / "configs" / "weeks.yaml"),
                           load_yaml(PROJECT_ROOT / "configs" / "pipeline.yaml"), PROJECT_ROOT, TRAINING)
    try:
        chosen_paths = choose_weeks(all_paths, arguments.draft)
    except FileNotFoundError as error:
        print("Stopped:", error)
        sys.exit(1)
    config = complete_config(load_yaml(arguments.config), chosen_paths, arguments.draft)
    version = config["version"]
    print("Version", version, "on", len(chosen_paths), "weeks:", ", ".join(config["training_weeks"]), flush=True)
    vocabulary, builder = fit_on_weeks(config, chosen_paths)
    vocabulary_path = PROJECT_ROOT / "configs" / "tokenizer" / ("vocabulary_" + version + ".json")
    save_vocabulary(vocabulary, vocabulary_path, may_replace=arguments.draft)
    report_path = PROJECT_ROOT / "reports" / ("vocabulary_" + version + ".md")
    previous = load_vocabulary(PROJECT_ROOT / config["previous_vocabulary"])
    report_path.write_text(build_report(vocabulary, builder, previous), encoding="utf-8")
    print("Vocabulary:", vocabulary_path)
    print("Report:", report_path)
    print("Done in", round(time.time() - start_time), "seconds")


if __name__ == "__main__":
    main()
