"""Phase 4: exploratory statistics of the merged NQ + ES week. Writes a report and figures.

Usage:
    uv run python scripts/run_eda.py configs/eda/nq_es_prototype_week.yaml

Run `merge_streams.py` first. It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eda.eda_figures import draw_activity, draw_moves, draw_stays  # noqa: E402
from src.eda.eda_report import build_report  # noqa: E402
from src.eda.eda_run import EdaResults, add_session, find_sessions  # noqa: E402

FIGURE_NAMES = {"moves": "phase4_moves_costs.png", "activity": "phase4_activity.png",
                "stays": "phase4_time_at_price.png"}


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def compute_results(config):
    """Runs the statistics on every session."""
    results = EdaResults(config, find_sessions(PROJECT_ROOT / config["merged_dir"]))
    for number, session_name in enumerate(results.session_names):
        start_time = time.time()
        row_count = add_session(results, number, PROJECT_ROOT)
        print(session_name, "{:,}".format(row_count), "messages,",
              round(time.time() - start_time), "seconds", flush=True)
    return results


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    results = compute_results(config)
    figures_dir = PROJECT_ROOT / config["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    draw_moves(results, figures_dir / FIGURE_NAMES["moves"])
    draw_activity(results, figures_dir / FIGURE_NAMES["activity"])
    draw_stays(results, figures_dir / FIGURE_NAMES["stays"])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(results, FIGURE_NAMES), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
