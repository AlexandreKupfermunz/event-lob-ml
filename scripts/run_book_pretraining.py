"""Everything for the transformer with the book, in one command. It can run alone during a night.

Usage:
    caffeinate -i uv run python scripts/run_book_pretraining.py

1. Writes the book of the first session, and checks in about 2 minutes that the model can learn.
2. Writes the books of the other sessions.
3. Pre-trains the model (2 passes) and measures the 10 validation days.
4. Writes the report.
Run the same command again to go on after a stop. The first step that fails stops everything.
"""

import pathlib
import subprocess
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = "configs/training/weeks_nq_book.yaml"
STEPS = [
    ("First session", ["scripts/build_books.py", CONFIG, "--first-only"]),
    ("Check: can the model learn by heart?", ["scripts/check_memory.py", CONFIG]),
    ("Books of every session", ["scripts/build_books.py", CONFIG]),
    ("Pre-training", ["scripts/pretrain.py", CONFIG, "medium"]),
    ("Report", ["scripts/report_book_pretraining.py", CONFIG]),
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
