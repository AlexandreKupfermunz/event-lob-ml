"""Computes the labels of every market and session, and the numbers of the report."""

import datetime
import json

import numpy as np

from src.calendars.cme_sessions import build_session
from src.eda.day_windows import DayWindow, build_day_windows, build_window_names, label_times, to_utc_ns
from src.eda.eda_run import commission_in_ticks
from src.eda.quotes import load_quotes
from src.ingestion.databento_download import compute_sha256
from src.labels import label_file
from src.labels.label_stats import CalibrationStats, LabelStats
from src.labels.price_path import PricePath
from src.labels.triple_barrier import Decisions, label_decisions
from src.labels.volatility import VolatilityForecast, fit_profile, flat_profile, squared_moves

SESSION_SECONDS = 23 * 3600
CALIBRATION_HORIZON = 60
OPEN_MINUTES = "09:30-09:35"


class LabelResults:
    """Everything the report needs."""

    def __init__(self, config, session_names):
        self.config = config
        self.session_names = session_names
        self.window_names = build_window_names(config["windows"])
        self.labels = LabelStats()
        self.calibration = CalibrationStats()
        self.profiles = {}
        self.dropped = {}         # (market, horizon) -> [no quote, past too short]


def find_state_sessions(folder):
    """Session dates of the `book_state` files."""
    names = sorted(path.stem for path in folder.glob("*.parquet"))
    if len(names) == 0:
        raise ValueError("No book state in " + str(folder) + ": run build_book.py --write-states")
    return names


def load_squares(market, session_name, step_seconds, root):
    """Squared moves of one session."""
    quotes = load_quotes(root / market["state_dir"] / (session_name + ".parquet"))
    session = build_session(datetime.date.fromisoformat(session_name))
    return squared_moves(PricePath(quotes), session.open_ns, session.close_ns, step_seconds)


def fit_market_profile(config, market, root):
    """Fits the shape of the day of one market, on the training sessions only."""
    settings = config["volatility"]
    squares = []
    for session_name in config["training_sessions"]:
        squares.append(load_squares(market, session_name, settings["step_seconds"], root))
    return fit_profile(squares, settings["step_seconds"], settings["profile_bin_seconds"])


def build_forecast(settings, squares, profile, session):
    """Volatility forecast of one session, with the settings of the config."""
    return VolatilityForecast(
        squares, profile, session.open_ns, settings["step_seconds"],
        settings["lookback_seconds"], settings["minimum_seconds"],
    )


def add_calibration(results, market_name, session_name, path, forecasts, session, windows):
    """Compares the expected and the real moves, on windows that do not overlap."""
    horizon_ns = CALIBRATION_HORIZON * 1_000_000_000
    times = np.arange(session.open_ns, session.close_ns - horizon_ns + 1, horizon_ns)
    moves = path.mid_at(times + horizon_ns) - path.mid_at(times)
    places = label_times(times, windows)
    session_date = datetime.date.fromisoformat(session_name)
    open_part = DayWindow(OPEN_MINUTES, to_utc_ns(session_date, "09:30"), to_utc_ns(session_date, "09:35"))
    is_training = session_name in results.config["training_sessions"]
    for profile_name, forecast in forecasts.items():
        expected = forecast.expected_move(times, CALIBRATION_HORIZON)
        for place, window in enumerate(windows):
            chosen = places == place
            key = (market_name, is_training, window.name, profile_name)
            results.calibration.add(key, moves[chosen], expected[chosen])
        chosen = label_times(times, [open_part]) == 0
        key = (market_name, is_training, OPEN_MINUTES, profile_name)
        results.calibration.add(key, moves[chosen], expected[chosen])


def add_session(results, market, session_name, root):
    """Labels one session of one market and writes its file. Returns the number of rows."""
    config = results.config
    settings = config["volatility"]
    session_date = datetime.date.fromisoformat(session_name)
    session = build_session(session_date)
    windows = build_day_windows(session_date, config["windows"])
    state_path = root / market["state_dir"] / (session_name + ".parquet")
    quotes = load_quotes(state_path)
    path = PricePath(quotes)
    squares = squared_moves(path, session.open_ns, session.close_ns, settings["step_seconds"])
    profile = results.profiles[market["name"]]
    forecast = build_forecast(settings, squares, profile, session)
    flat = build_forecast(settings, squares, flat_profile(SESSION_SECONDS, settings["profile_bin_seconds"]), session)
    add_calibration(results, market["name"], session_name, path,
                    {"with": forecast, "without": flat}, session, windows)

    tables = []
    for horizon in market["horizons_seconds"]:
        decisions = Decisions(quotes, path, forecast, session, horizon, config["decision_interval_seconds"])
        dropped = results.dropped.setdefault((market["name"], horizon), [0, 0])
        dropped[0] += decisions.no_quote_count
        dropped[1] += decisions.short_past_count
        for multiple in config["barrier_multiples"]:
            labels = label_decisions(path, decisions, multiple)
            results.labels.add(market["name"], session_name, windows, decisions, multiple, labels,
                               commission_in_ticks(market))
            tables.append(label_file.to_table(decisions, multiple, labels))
    metadata = {
        "symbol": market["symbol"],
        "session_date": session_name,
        "book_state_sha256": compute_sha256(state_path),
        "training_sessions": json.dumps(config["training_sessions"]),
        "volatility": json.dumps(settings),
        "profile": json.dumps(profile.shape.tolist()),
    }
    label_file.write_label_file(root / market["output_dir"] / (session_name + ".parquet"), tables, metadata)
    return sum(table.num_rows for table in tables)
