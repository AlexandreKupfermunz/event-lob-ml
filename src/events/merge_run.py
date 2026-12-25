"""Merges the two markets on one session, writes the file and checks it."""

from src.book.messages import read_session_metadata
from src.events.market_stream import MarketStream
from src.events.merge_checks import MergeChecks
from src.events.merge_report import SessionSummary
from src.events.merged_file import MergedFileWriter
from src.events.stream_merge import merge_blocks


def open_streams(config, session_name, root):
    """Opens the session of each market."""
    streams = []
    for market in config["markets"]:
        folder = root / market["input_dir"]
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


def merge_session(config, session_name, root):
    """Writes and checks one session. Returns its SessionSummary."""
    streams = open_streams(config, session_name, root)
    metadata = read_common_metadata(streams)
    output_path = root / config["output_dir"] / session_name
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
