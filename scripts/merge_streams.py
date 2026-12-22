"""Merges NQ and ES into one stream per session, checks it and writes a report.

Usage:
    uv run python scripts/merge_streams.py configs/events/nq_es_prototype_week.yaml

Run `build_book.py --write-states` for each market first.
It uses no network and costs nothing.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.book.messages import read_session_metadata  # noqa: E402
from src.events.market_stream import MarketStream  # noqa: E402
from src.events.merge_checks import MergeChecks  # noqa: E402
from src.events.merge_report import SessionSummary, build_report  # noqa: E402
from src.events.merged_file import MergedFileWriter  # noqa: E402
from src.events.stream_merge import merge_blocks  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_session_names(config):
    """Lists the session files. Every market must have the same sessions."""
    names_by_market = []
    for market in config["markets"]:
        folder = PROJECT_ROOT / market["input_dir"] / "mbo"
        names_by_market.append(sorted(path.name for path in folder.glob("*.parquet")))
    for names in names_by_market:
        if names != names_by_market[0]:
            raise ValueError("The markets do not have the same sessions")
    if len(names_by_market[0]) == 0:
        raise ValueError("No session file: run phase 2 first")
    return names_by_market[0]


def open_streams(config, session_name):
    """Opens the session of each market."""
    streams = []
    for market in config["markets"]:
        folder = PROJECT_ROOT / market["input_dir"]
        stream = MarketStream(
            market["name"], market["symbol"], folder / "mbo" / session_name,
            folder / "book_state" / session_name, folder / "queue_position" / session_name,
            config["block_rows"],
        )
        streams.append(stream)
    return streams


def read_common_metadata(streams):
    """Reads the session metadata. It must be the same for every market."""
    metadata = read_session_metadata(streams[0].mbo_path)
    for stream in streams:
        if read_session_metadata(stream.mbo_path) != metadata:
            raise ValueError("The markets do not have the same session times or tick size")
    return metadata


def merge_session(config, session_name):
    """Writes and checks one session. Returns its SessionSummary."""
    streams = open_streams(config, session_name)
    metadata = read_common_metadata(streams)
    output_path = PROJECT_ROOT / config["output_dir"] / session_name
    writer = MergedFileWriter(output_path, streams, metadata)
    for block in merge_blocks(streams, config["block_rows"]):
        writer.write(block)
    writer.finish()

    checks = MergeChecks(streams)
    checks.run(output_path, config["block_rows"])
    rows_by_symbol = {}
    snapshot_rows = 0
    for stream in streams:
        rows_by_symbol[stream.symbol] = stream.row_count
        snapshot_rows = snapshot_rows + stream.snapshot_row_count
    checks.streams = None         # frees the memory before the next session
    megabytes = output_path.stat().st_size / 1e6
    return SessionSummary(metadata["session_date"], rows_by_symbol, snapshot_rows, checks, megabytes)


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    summaries = []
    problem_count = 0
    for session_name in find_session_names(config):
        start_time = time.time()
        summary = merge_session(config, session_name)
        summaries.append(summary)
        problem_count = problem_count + summary.checks.problem_count()
        print(summary.session_date, "{:,}".format(summary.checks.row_count), "rows,",
              round(summary.megabytes), "MB,", round(time.time() - start_time), "seconds, problems:",
              summary.checks.problem_count(), flush=True)

    symbols = [market["symbol"] for market in config["markets"]]
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(symbols, summaries), encoding="utf-8")
    print("Total:", "{:,}".format(sum(item.checks.row_count for item in summaries)), "rows")
    print("Report:", report_path)
    if problem_count > 0:
        print("Some checks failed. Do not use these files.")
        sys.exit(1)


if __name__ == "__main__":
    main()
