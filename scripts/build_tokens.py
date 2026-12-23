"""Phase 7: turns the merged NQ + ES stream into tokens, and writes a report on the vocabulary.

Usage:
    uv run python scripts/build_tokens.py configs/tokenizer/nq_es_v1.yaml

Run `build_book.py --write-states` and `merge_streams.py` first. It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.eda_run import find_sessions  # noqa: E402
from src.tokenizer.token_report import build_report  # noqa: E402
from src.tokenizer.token_run import fit_vocabulary, write_session_tokens  # noqa: E402
from src.tokenizer.vocabulary import save_vocabulary  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    start_time = time.time()
    vocabulary = fit_vocabulary(config, PROJECT_ROOT)
    save_vocabulary(vocabulary, PROJECT_ROOT / config["vocabulary_path"])
    print("Vocabulary:", config["vocabulary_path"], round(time.time() - start_time), "seconds", flush=True)

    counts_by_session = {}
    for session_name in find_sessions(PROJECT_ROOT / config["merged_dir"]):
        start_time = time.time()
        counts = write_session_tokens(config, session_name, vocabulary, PROJECT_ROOT)
        counts_by_session[session_name] = counts
        print(session_name, "{:,}".format(int(counts["market"].sum()) + 1), "tokens,",
              round(time.time() - start_time), "seconds", flush=True)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, vocabulary, counts_by_session), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
