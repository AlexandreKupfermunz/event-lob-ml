"""Runs every statistic on every session. The report and the figures only read the result."""

import datetime
import pathlib

import numpy as np

from src.eda.book_stats import BookStats
from src.eda.day_windows import build_day_windows, build_window_names
from src.eda.message_stats import SESSION_MINUTES, MessageStats
from src.eda.move_stats import MoveStats, measure_moves
from src.eda.order_stats import OrderStats
from src.eda.quotes import load_quotes
from src.eda.return_stats import minute_volatility, sample_returns
from src.eda.sweep_stats import SweepStats


def commission_in_ticks(market):
    """Commission of a round trip, in ticks of this market."""
    return market["commission_dollars"] / market["dollars_per_tick"]


class EdaResults:
    """All the numbers of phase 4, without the lead-lag."""

    def __init__(self, config, session_names):
        self.config = config
        self.session_names = session_names
        self.market_names = [market["name"] for market in config["markets"]]
        self.window_names = build_window_names(config["windows"])
        symbols = [market["symbol"] for market in config["markets"]]
        session_count = len(session_names)
        market_count = len(symbols)
        window_count = len(self.window_names)
        self.messages = MessageStats(symbols, session_count, window_count, config["context_messages"])
        self.book = BookStats(session_count, market_count, window_count, config["depth"])
        self.moves = MoveStats()
        self.orders = OrderStats(session_count, market_count, window_count, config["distance_limits"])
        self.sweeps = SweepStats(session_count, market_count, window_count)
        self.returns = {}                   # (session, market, step) -> basis points
        self.volatility = np.full((session_count, market_count, SESSION_MINUTES), np.nan)

    def volatility_by_minute(self):
        """Median and highest session for each [market, minute].

        NaN = no session has a valid quote during the whole minute (always true at 18:00).
        """
        known = np.ma.masked_invalid(self.volatility)
        medians = np.ma.filled(np.ma.median(known, axis=0), np.nan)
        maxima = np.ma.filled(np.ma.max(known, axis=0), np.nan)
        return medians, maxima


def find_sessions(folder):
    """Lists the session dates of the merged files."""
    names = sorted(path.stem for path in pathlib.Path(folder).glob("*.parquet"))
    if len(names) == 0:
        raise ValueError("No merged file: run merge_streams.py first")
    return names


def add_market(results, number, market_number, windows, root):
    """Adds the statistics that need the book of one market."""
    config = results.config
    market = config["markets"][market_number]
    path = root / market["state_dir"] / (results.session_names[number] + ".parquet")
    quotes = load_quotes(path)
    results.book.add_session(number, market_number, path, quotes, windows, config["block_rows"])
    commission = commission_in_ticks(market)
    for place, window in enumerate(windows):
        for horizon in config["horizons_seconds"]:
            result = measure_moves(quotes, window, horizon, commission)
            results.moves.add(number, market_number, place, horizon, result)
    open_ns = windows[0].start_ns
    close_ns = windows[-1].end_ns
    for step in config["return_steps_seconds"]:
        results.returns[(number, market_number, step)] = sample_returns(quotes, open_ns, close_ns, step)
    results.volatility[number, market_number] = minute_volatility(
        quotes, open_ns, close_ns, config["volatility_step_seconds"],
    )


def add_orders(results, number, market_number, merged_path, windows):
    """Adds the lives of the orders and the sweeps of one market."""
    symbol = results.config["markets"][market_number]["symbol"]
    for stats in [results.orders, results.sweeps]:
        stats.add_session(number, market_number, merged_path, symbol, results.messages.symbol_codes,
                          windows, results.config["block_rows"])


def add_session(results, number, root):
    """Adds one session. Returns its number of messages."""
    config = results.config
    session_name = results.session_names[number]
    windows = build_day_windows(datetime.date.fromisoformat(session_name), config["windows"])
    merged_path = root / config["merged_dir"] / (session_name + ".parquet")
    row_count = results.messages.add_session(number, merged_path, windows, config["block_rows"])
    for market_number in range(len(results.market_names)):
        add_market(results, number, market_number, windows, root)
        add_orders(results, number, market_number, merged_path, windows)
    return row_count
