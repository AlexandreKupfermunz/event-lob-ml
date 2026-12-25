"""Rebuilds the book of one market on consecutive sessions, checks it and writes the states."""

import time

from src.book import messages, observers, validation_report
from src.book.ofi_check import OfiCheckObserver
from src.book.replay import BookReplay


def build_file_observers(config, session_path, root):
    """Creates the observers that write the states and the queue positions of one session."""
    metadata = messages.read_session_metadata(session_path)
    file_metadata = {}
    for name, value in metadata.items():
        file_metadata[name] = str(value)
    state_path = root / config["state_dir"] / session_path.name
    queue_path = root / config["queue_dir"] / session_path.name
    return [
        observers.BookStateObserver(state_path, config["depth"], file_metadata),
        observers.QueueObserver(queue_path, file_metadata),
    ]


def run_session(replay, config, session_path, must_write, root):
    """Replays one session. Returns its SessionResult."""
    metadata = messages.read_session_metadata(session_path)
    ofi_check = OfiCheckObserver(metadata["open_ns"], config["ofi_window_seconds"])
    session_observers = [ofi_check]
    if must_write:
        session_observers.extend(build_file_observers(config, session_path, root))
    checks = replay.run_session(session_path, session_observers)
    for observer in session_observers:
        observer.finish()
    return validation_report.SessionResult(metadata, checks, ofi_check.results())


def run_sessions(config, session_paths, must_write, root):
    """Replays the sessions of ONE week, in time order: the first one starts with a snapshot."""
    replay = BookReplay(config["depth"], config["block_rows"])
    results = []
    for session_path in session_paths:
        start_time = time.time()
        result = run_session(replay, config, session_path, must_write, root)
        results.append(result)
        print(result.session_date, "{:,}".format(result.checks.counts["events"]), "events,",
              round(time.time() - start_time), "seconds, problems:", result.problems(), flush=True)
    return results
