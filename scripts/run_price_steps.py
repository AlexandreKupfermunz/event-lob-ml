"""Everything for the price steps, in one command.

Usage:
    caffeinate -i uv run python scripts/run_price_steps.py

1. Cuts the price of the training weeks into steps (about 1 minute).
2. Checks a writer without information, then the complete model, and gives the time of the training.
3. Trains the transformer with summaries, which writes the future step by step.
4. Writes the report.
Run the same command again to go on after a stop. The first step that fails stops everything.
"""

import pathlib
import subprocess
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = "configs/price/steps_nq.yaml"
STEPS = [
    ("Price steps of the training weeks", ["scripts/build_price_steps.py", CONFIG]),
    ("Checks before the long training", ["scripts/check_price_steps.py", CONFIG]),
    ("Fine-tuning with the price steps", ["scripts/run_price_step_finetuning.py", CONFIG]),
    ("Report", ["scripts/report_price_steps.py", CONFIG]),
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
