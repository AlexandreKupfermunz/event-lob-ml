"""Everything for the prediction of the price on several weeks, in one command.

Usage:
    caffeinate -i uv run python scripts/run_price_weeks.py

1. Checks the two transformers on this machine, and gives their speed (a few minutes).
2. Writes the new features of each session.
3. Trains the references: logistic regression and LightGBM. Writes a first report.
4. Trains the transformer on the price, without then with the summaries of the older past.
5. Writes the complete report.
Run the same command again to go on after a stop. The first step that fails stops everything.
"""

import pathlib
import subprocess
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = "configs/price/weeks_nq.yaml"
STEPS = [
    ("Check of the two transformers", ["scripts/check_price_models.py", CONFIG]),
    ("New features", ["scripts/build_price_features.py", CONFIG]),
    ("References without transformer", ["scripts/run_price_reference.py", CONFIG]),
    ("First report", ["scripts/report_price.py", CONFIG]),
    ("Fine-tuning of the two transformers", ["scripts/run_price_finetuning.py", CONFIG]),
    ("Complete report", ["scripts/report_price.py", CONFIG]),
]


def main():
    """Script entry point."""
    for number, (title, arguments) in enumerate(STEPS):
        print("\n== {} of {}: {}".format(number + 1, len(STEPS), title), flush=True)
        try:
            result = subprocess.run([sys.executable] + arguments, cwd=PROJECT_ROOT, check=False)
        except KeyboardInterrupt:
            print("\nStopped. Run the same command again to go on.")
            sys.exit(1)
        if result.returncode != 0:
            print("\nStopped at this step. Nothing after it was started.")
            sys.exit(result.returncode)
    print("\nAll done.")


if __name__ == "__main__":
    main()
