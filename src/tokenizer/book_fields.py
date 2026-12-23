"""Raw values of the fields that describe the book, once the message has arrived.

Every function returns one whole number per message of ONE market, NO_VALUE = no value.
"""

import numpy as np

from src.events.merged_schema import NO_STATE, NO_VALUE
from src.tokenizer.session_data import BOOK_LEVELS, take_states

IMBALANCE_SCALE = 1000


def compute_spread(best_bid, best_ask, after):
    """Spread in ticks. No value when a side is empty or when the book is crossed (before the open)."""
    spread_by_state = best_ask - best_bid
    is_wrong = (best_bid == NO_VALUE) | (best_ask == NO_VALUE) | (spread_by_state <= 0)
    spread_by_state[is_wrong] = NO_VALUE
    return take_states(spread_by_state, after)


def compute_best_size(book, side):
    """Contracts at the best price. No value when the side is empty."""
    sizes = book.read_state(side + "_size_0").astype(np.int32)
    sizes[sizes == 0] = NO_VALUE
    return take_states(sizes, book.after)


def compute_imbalance(book):
    """(bid - ask) / (bid + ask) for the contracts of levels 1 to 5, in thousandths."""
    totals = {}
    for side in ["bid", "ask"]:
        total = book.read_state(side + "_size_0").astype(np.int64)
        for level in range(1, BOOK_LEVELS):
            total = total + book.read_state(side + "_size_" + str(level))
        totals[side] = total
    both = totals["bid"] + totals["ask"]
    has_orders = both > 0
    imbalance = np.full(len(both), NO_VALUE, dtype=np.int32)
    share = (totals["bid"][has_orders] - totals["ask"][has_orders]) / both[has_orders]
    imbalance[has_orders] = np.rint(IMBALANCE_SCALE * share)
    return take_states(imbalance, book.after)


def compute_mid_move(best_bid, best_ask, after):
    """Move of the mid since the message before of the same market, in half ticks."""
    double_mid = best_bid + best_ask
    double_mid[(best_bid == NO_VALUE) | (best_ask == NO_VALUE)] = NO_VALUE
    mid = take_states(double_mid, after)
    move = np.full(len(after), NO_VALUE, dtype=np.int32)
    is_known = (mid[1:] != NO_VALUE) & (mid[:-1] != NO_VALUE)
    move[1:][is_known] = mid[1:][is_known] - mid[:-1][is_known]
    return move
