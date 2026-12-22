"""How long does an order live, and how long does it stay at one price?

An order is added at 100, moved to 101 after 40 ms and cancelled after 50 ms:
- one life of 50 ms (from the A to the C),
- two stays: 40 ms at 100, then 10 ms at 101.

A stay ends when an M changes the price. A change of the size alone does not end it.
A duration is complete only if we saw the start and the end. The others are only counted.
"""

import dataclasses

import numpy as np

from src.events.merged_schema import ACTION_CODES

ENDINGS = ["filled", "cancelled", "cancelled after a partial fill", "expired at the close",
           "alive at the end", "moved"]
FILLED, CANCELLED, PARTIAL, EXPIRED, ALIVE, MOVED = range(len(ENDINGS))


@dataclasses.dataclass
class Spans:
    """Lives or stays. One value per life or per stay."""

    has_start: np.ndarray       # False = the order was already there at the start of the session
    window: np.ndarray          # part of the day of the start
    distance: np.ndarray        # ticks from the best price of the same side, at the start
    duration_ns: np.ndarray     # not usable if the ending is ALIVE
    ending: np.ndarray


def find_life_starts(rows):
    """True for the first row of each life. An A always starts a new life."""
    is_start = rows["action"] == ACTION_CODES["A"]
    is_start[0] = True
    is_start[1:] |= rows["order_id"][1:] != rows["order_id"][:-1]
    return is_start


def sum_final_fills(rows, is_start, last_rows):
    """Contracts filled in the last event of each life, and True if the life has any fill."""
    fills = np.where(rows["action"] == ACTION_CODES["F"], rows["size"], 0)
    filled_before = np.cumsum(fills) - fills
    is_new_event = is_start.copy()
    is_new_event[1:] |= rows["event"][1:] != rows["event"][:-1]
    event_starts = np.flatnonzero(is_new_event)
    final_event_starts = event_starts[np.searchsorted(event_starts, last_rows, side="right") - 1]
    filled_at_end = filled_before[last_rows] + fills[last_rows]
    final_fills = filled_at_end - filled_before[final_event_starts]
    all_fills = filled_at_end - filled_before[np.flatnonzero(is_start)]
    return final_fills, all_fills > 0


def classify_endings(rows, is_start, last_rows, close_ns):
    """Says how each life ends.

    Filled = the fills of the last event cover the size removed by the C.
    Expired = cancelled by CME after the close: this is not a decision of the trader.
    """
    is_cancel = rows["action"] == ACTION_CODES["C"]
    if np.count_nonzero(is_cancel) != np.count_nonzero(is_cancel[last_rows]):
        raise ValueError("An order has a message after its C")
    final_fills, has_fill = sum_final_fills(rows, is_start, last_rows)
    endings = np.full(len(last_rows), CANCELLED, dtype=np.int8)
    endings[has_fill] = PARTIAL
    endings[rows["ts_event_ns"][last_rows] >= close_ns] = EXPIRED
    endings[final_fills >= rows["size"][last_rows]] = FILLED
    endings[~is_cancel[last_rows]] = ALIVE
    return endings


def measure_lives(rows, is_start, last_rows, endings):
    """One span per order, from its A to its C."""
    first_rows = np.flatnonzero(is_start)
    return Spans(
        has_start=rows["action"][first_rows] == ACTION_CODES["A"],
        window=rows["window"][first_rows],
        distance=rows["distance"][first_rows],
        duration_ns=rows["ts_event_ns"][last_rows] - rows["ts_event_ns"][first_rows],
        ending=endings,
    )


def measure_stays(rows, is_start, last_rows, endings):
    """One span per price of each order."""
    is_move = (rows["action"] == ACTION_CODES["M"]) & (rows["new_distance"] != rows["distance"])
    stay_starts = np.flatnonzero(is_start | is_move)
    lives = np.cumsum(is_start)[stay_starts] - 1
    is_last_stay = np.ones(len(stay_starts), dtype=bool)
    is_last_stay[:-1] = lives[1:] != lives[:-1]
    end_rows = last_rows[lives]
    end_rows[~is_last_stay] = stay_starts[1:][~is_last_stay[:-1]]
    ending = np.full(len(stay_starts), MOVED, dtype=np.int8)
    ending[is_last_stay] = endings[lives[is_last_stay]]
    starts_with_move = is_move[stay_starts]
    return Spans(
        has_start=starts_with_move | (rows["action"][stay_starts] == ACTION_CODES["A"]),
        window=rows["window"][stay_starts],
        distance=np.where(starts_with_move, rows["new_distance"][stay_starts], rows["distance"][stay_starts]),
        duration_ns=rows["ts_event_ns"][end_rows] - rows["ts_event_ns"][stay_starts],
        ending=ending,
    )


def count_modifications(rows, is_start):
    """Number of M of each life."""
    is_modify = (rows["action"] == ACTION_CODES["M"]).astype(np.int32)
    return np.add.reduceat(is_modify, np.flatnonzero(is_start))


def measure_orders(rows, close_ns):
    """rows: result of `group_by_order`. Returns the lives, the stays and the number of M of each life."""
    is_start = find_life_starts(rows)
    last_rows = np.append(np.flatnonzero(is_start)[1:], len(is_start)) - 1
    endings = classify_endings(rows, is_start, last_rows, close_ns)
    lives = measure_lives(rows, is_start, last_rows, endings)
    stays = measure_stays(rows, is_start, last_rows, endings)
    return lives, stays, count_modifications(rows, is_start)
