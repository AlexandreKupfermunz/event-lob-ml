"""Merges the messages of several markets into one causal stream.

Rules:
1. The rows are sorted by ts_recv. Inside one market, the file order is kept.
2. Same ts_recv in two markets: the market that is first in the config comes first.
3. Pointer to the OTHER market: last book state with a strictly smaller ts_recv.
   So the choice of rule 2 never gives information to anyone.
4. Pointer to the SAME market: last book state before the start of the current event.
A pointer is a row number in the `book_state` file of the same session, from 0.
"""

import numpy as np

from src.events.merged_schema import ACTION_CODES, NO_STATE, NO_VALUE, SIDE_CODES, state_column


def merge_order(times_by_market):
    """Returns the order that sorts the markets, written one after the other, by time.

    The sort is stable: for equal times, the first market stays first,
    and the messages of one market stay in their own order.
    """
    return np.argsort(np.concatenate(times_by_market), kind="stable")


def find_own_state(state_event_index, event_index):
    """Last state of the same market from an event that is finished before this message.

    A state has the event_index of the LAST message of its event. So the state of the
    current event has an index at or after this message, and "strictly before" excludes it.
    """
    return (np.searchsorted(state_event_index, event_index, side="left") - 1).astype(np.int32)


def find_other_state(state_ts_recv_ns, ts_recv_ns):
    """Last state of the other market that is known strictly before this message."""
    return (np.searchsorted(state_ts_recv_ns, ts_recv_ns, side="left") - 1).astype(np.int32)


def distance_to_best(states, own_state_row, side, price_ticks):
    """Distance of a price to the best price of its side, before the event, in ticks.

    0 = best price, > 0 = behind, < 0 = better. NO_VALUE if there is no best price yet.
    """
    has_state = own_state_row != NO_STATE
    safe_row = np.where(has_state, own_state_row, 0)
    is_bid = side == SIDE_CODES["B"]
    is_ask = side == SIDE_CODES["A"]
    best_price = np.where(is_bid, states.best_bid[safe_row], states.best_ask[safe_row])
    distance = np.where(is_bid, best_price - price_ticks, price_ticks - best_price)
    is_known = has_state & (is_bid | is_ask) & (best_price != NO_VALUE) & (price_ticks != NO_VALUE)
    return np.where(is_known, distance, NO_VALUE).astype(np.int32)


def add_new_distance(block, states, own_state_row):
    """Adds `new_distance_ticks`: where a modified order goes. Only for the messages M."""
    distance = distance_to_best(states, own_state_row, block["side"], block["price_ticks"])
    is_modify = block["action"] == ACTION_CODES["M"]
    block["new_distance_ticks"] = np.where(is_modify, distance, NO_VALUE).astype(np.int32)


def add_state_rows(block, stream, streams):
    """Adds one pointer per market."""
    for other in streams:
        if other is stream:
            rows = find_own_state(stream.states.event_index, block["event_index"])
            add_new_distance(block, stream.states, rows)
        else:
            rows = find_other_state(other.states.ts_recv_ns, block["ts_recv_ns"])
        block[state_column(other.name)] = rows


def find_block_ends(streams, first_rows, block_rows):
    """Finds where the next block stops in each market.

    All the markets are cut at the same time, so the blocks can be written one after the
    other. Rows with the same ts_recv are never separated.
    """
    limit = None
    for stream, first_row in zip(streams, first_rows):
        limit_row = first_row + block_rows
        if limit_row < stream.row_count:
            candidate = stream.ts_recv_ns[limit_row]
            if limit is None or candidate < limit:
                limit = candidate
    end_rows = []
    for stream in streams:
        if limit is None:
            end_rows.append(stream.row_count)
        else:
            end_rows.append(int(np.searchsorted(stream.ts_recv_ns, limit, side="left")))
    if limit is not None and end_rows == first_rows:
        raise ValueError("Too many messages with the same ts_recv: increase block_rows")
    return end_rows


def build_merged_block(streams, row_counts):
    """Reads the next rows of each market and merges them. One NumPy array per column."""
    blocks = []
    for market_code, (stream, row_count) in enumerate(zip(streams, row_counts)):
        block = stream.read_block(row_count)
        block["symbol"] = np.full(row_count, market_code, dtype=np.int8)
        add_state_rows(block, stream, streams)
        blocks.append(block)
    order = merge_order([block["ts_recv_ns"] for block in blocks])
    merged = {}
    for name in blocks[0]:
        merged[name] = np.concatenate([block[name] for block in blocks])[order]
    return merged


def merge_blocks(streams, block_rows):
    """Yields the merged session, block after block."""
    first_rows = [0] * len(streams)
    last_rows = [stream.row_count for stream in streams]
    while first_rows != last_rows:
        end_rows = find_block_ends(streams, first_rows, block_rows)
        row_counts = []
        for first_row, end_row in zip(first_rows, end_rows):
            row_counts.append(end_row - first_row)
        yield build_merged_block(streams, row_counts)
        first_rows = end_rows
