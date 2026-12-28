"""Phase 9: new features of each session, for the references (last 10 seconds, 10 levels of the book).

Usage:
    uv run python scripts/build_price_features.py configs/price/weeks_nq.yaml

The files of `build_books.py` are needed. A session already written is not written again.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.price_features import write_session  # noqa: E402
from src.training.price_days import CHOICE, TEST, TRAINING, check_roles, list_sessions  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    check_roles(config)
    names = [name for role in [TRAINING, CHOICE, TEST] for name in list_sessions(config, role)]
    written = 0
    for number, session_name in enumerate(names):
        if write_session(config, session_name, PROJECT_ROOT):
            written = written + 1
        print("\r  {} ({} of {})   ".format(session_name, number + 1, len(names)), end="", flush=True)
    print("\n  {} sessions written, {} already done".format(written, len(names) - written))


if __name__ == "__main__":
    main()
