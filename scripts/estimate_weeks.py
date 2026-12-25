"""Price of the weeks of plan B that are not bought yet. Free: this script cannot buy or download anything.

Usage:
    uv run python scripts/estimate_weeks.py configs/downloads/full_period_weeks.yaml
"""

import datetime
import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.databento_client import create_client  # noqa: E402
from src.ingestion.spending import find_spending  # noqa: E402
from src.ingestion.week_estimate import build_report, estimate_week, list_weeks_to_buy, week_cost  # noqa: E402

OTHER_CONFIGS = ["weeks.yaml", "budget.yaml", "known_data_problems.yaml"]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = {}
    for path in [sys.argv[1]] + [PROJECT_ROOT / "configs" / name for name in OTHER_CONFIGS]:
        with open(path, "r", encoding="utf-8") as handle:
            config.update(yaml.safe_load(handle))
    client = create_client(PROJECT_ROOT)
    estimates = []
    for week_config in list_weeks_to_buy(config, RAW_ROOT):
        estimate = estimate_week(client, config, week_config)
        estimates.append(estimate)
        print("{}  {:10s}  {}  ${:.2f}".format(week_config["sunday"], week_config["role"],
                                               " ".join(estimate.contracts.values()), week_cost(estimate)), flush=True)
    asked_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = build_report(config, estimates, asked_at, find_spending(client, RAW_ROOT)[0])
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print("Nothing was bought. Report:", report_path)


if __name__ == "__main__":
    main()
