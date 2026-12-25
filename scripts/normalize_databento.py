"""Phase 2: converts a raw Databento MBO file to Parquet, one file per CME session.

Usage:
    uv run --extra data python scripts/normalize_databento.py configs/normalization/nq_prototype_week.yaml
    uv run --extra data python scripts/normalize_databento.py configs/normalization/nq_prototype_week.yaml --overwrite

It uses no network and costs nothing. The raw file is only read.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.normalization import databento_mbo, quality_report, week_start  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_expected_tick_size(product):
    """Reads the tick size of a product in configs/universe.yaml."""
    universe = load_yaml(PROJECT_ROOT / "configs" / "universe.yaml")
    for target in universe["targets"]:
        if target["symbol"] == product:
            return target["tick_size"]
    raise ValueError("Product not in configs/universe.yaml: " + product)


def read_checked_tick_size(config):
    """Reads the tick size in the definition file and compares it with our config."""
    tick_size, instrument_id = databento_mbo.read_definition(PROJECT_ROOT / config["definition_path"])
    expected = find_expected_tick_size(config["product"])
    if tick_size != expected:
        raise ValueError("Tick size: " + str(tick_size) + " in the data, " + str(expected) + " in the config")
    print("Instrument", instrument_id, "tick size", tick_size)
    return tick_size


def find_week_start(config):
    """Number of messages to skip at the start of the file. 0 for a week with a good Sunday."""
    problems = load_yaml(PROJECT_ROOT / "configs" / "known_data_problems.yaml")
    blocks = databento_mbo.read_mbo_blocks(PROJECT_ROOT / config["mbo_path"], config["chunk_rows"])
    skipped_rows = week_start.find_first_row(blocks, problems["broken_sunday_snapshots_since"])
    if skipped_rows > 0:
        print("Broken Sunday:", "{:,}".format(skipped_rows), "messages before Monday 00:00 UTC are ignored")
    return skipped_rows


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    config = load_yaml(sys.argv[1])
    output_dir = PROJECT_ROOT / config["output_dir"]
    existing_files = sorted(output_dir.glob("*.parquet"))
    if len(existing_files) > 0 and "--overwrite" not in sys.argv:
        print("Already done:", len(existing_files), "files in", output_dir)
        print("Add --overwrite to build them again.")
        return

    start_time = time.time()
    tick_size = read_checked_tick_size(config)
    skipped_rows = find_week_start(config)
    blocks = databento_mbo.read_mbo_blocks(PROJECT_ROOT / config["mbo_path"], config["chunk_rows"])
    qualities = databento_mbo.normalize_blocks(
        week_start.skip_rows(blocks, skipped_rows), output_dir, tick_size, config["venue"], config["symbol"],
        config["quality"], skipped_rows,
    )

    report = quality_report.build_report(config["symbol"], qualities, config["quality"], skipped_rows)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(report, encoding="utf-8")

    total_messages = 0
    problem_count = 0
    for quality in qualities:
        total_messages = total_messages + quality.counts["messages"]
        problem_count = problem_count + len(quality.problems())
        print(quality.session.session_date, "{:,}".format(quality.counts["messages"]), "messages", quality.problems())
    print("Total:", "{:,}".format(total_messages), "messages in", round(time.time() - start_time), "seconds")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Read the report before phase 3.")
        sys.exit(1)


if __name__ == "__main__":
    main()
