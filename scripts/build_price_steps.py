"""Price steps: cuts the price of each training session into steps, then computes the cases of the words.

Usage:
    uv run python scripts/build_price_steps.py configs/price/steps_nq.yaml

Training weeks only. The run stops if the steps do not give back every label. A file already written is kept.
"""

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.labels.step_file import write_session_steps  # noqa: E402
from src.tokenizer.step_words import write_words  # noqa: E402
from src.training.price_days import TRAINING, check_roles, list_sessions  # noqa: E402
from src.training.step_config import load_step_configs  # noqa: E402
from src.training.step_words_data import fit_words  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config, _ = load_step_configs(sys.argv[1], PROJECT_ROOT)
    check_roles(config)
    names = list_sessions(config, TRAINING)
    written = 0
    for number, session_name in enumerate(names):
        if write_session_steps(config, session_name, PROJECT_ROOT):
            written = written + 1
        print("\r  {} ({} of {})   ".format(session_name, number + 1, len(names)), end="", flush=True)
    print("\n  {} sessions written, {} already done".format(written, len(names) - written))
    words_path = PROJECT_ROOT / config["words_path"]
    if words_path.exists():
        print("  cases of the words: already done")
        return
    words = {horizon: fit_words(config, names, horizon, PROJECT_ROOT) for horizon in config["horizons"]}
    note = "Written by scripts/build_price_steps.py from the sessions {} to {}, weeks {}".format(
        names[0], names[-1], ", ".join(config["training_weeks"]))
    write_words(words, note, words_path)
    print("  cases of the words written:", config["words_path"])


if __name__ == "__main__":
    main()
