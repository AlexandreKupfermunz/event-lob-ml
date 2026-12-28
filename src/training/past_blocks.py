"""The older past of a decision, cut in blocks that grow with the distance. No PyTorch here.

Example with blocks of 16 and 32 messages, 2 of each, after the last 2048 messages:
    oldest  [32] [32] [16] [16] [2048 messages read one by one]  decision
The blocks are in the order of the time. One summary per block is made later, by the model.
At the start of a session, the missing messages are empty (0 = [PAD]).
"""

import dataclasses

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND

NUMBER_COUNT = 3                       # age, duration, is the block empty
SMALLEST_SECONDS = 0.001


@dataclasses.dataclass(frozen=True)
class PastLayout:
    """Sizes of the blocks, from the oldest to the nearest."""

    block_sizes: tuple                 # one size per block

    @property
    def message_count(self):
        """Messages in all the blocks."""
        return sum(self.block_sizes)

    @property
    def starts(self):
        """Place of the first message of each block."""
        return np.concatenate([[0], np.cumsum(self.block_sizes)[:-1]]).astype(np.int64)


def build_layout(past_config):
    """block_sizes in the config: from the nearest to the oldest."""
    sizes = []
    for size in reversed(past_config["block_sizes"]):
        sizes += [size] * past_config["blocks_per_size"]
    return PastLayout(tuple(sizes))


def read_past(session, last_message, context_length, layout):
    """Messages of the blocks before the last `context_length` messages.

    Returns (tokens [message, every field], times). Times of missing messages: 0.
    """
    end = last_message - context_length + 1              # first message that is read one by one
    start = end - layout.message_count
    known_start = max(start, 0)
    tokens = np.zeros((layout.message_count, session.tokens.shape[1]), dtype=np.uint8)
    times = np.zeros(layout.message_count, dtype=np.int64)
    if end > known_start:
        rows = session.rows.read(known_start, end - known_start)
        block = np.asarray(session.tokens[rows[0]:rows[-1] + 1])
        tokens[known_start - start:] = block[rows - rows[0]]
        times[known_start - start:] = np.asarray(session.times[rows[0]:rows[-1] + 1])[rows - rows[0]]
    return tokens, times


def describe_blocks(times, last_time, layout):
    """[block, 3]: logarithm of the age of its last message and of its duration, and 1 if it is empty.

    Seconds, counted from the last message that is known at the decision.
    """
    starts = layout.starts
    ends = starts + np.array(layout.block_sizes) - 1
    is_known = times > 0
    # The missing messages are always the oldest ones: the first known message of a block.
    first_known = np.argmax(is_known) if np.any(is_known) else len(times)
    is_empty = ends < first_known
    first_places = np.minimum(np.maximum(starts, first_known), ends)
    ages = (last_time - times[ends]) / NANOSECONDS_PER_SECOND
    durations = (times[ends] - times[first_places]) / NANOSECONDS_PER_SECOND
    numbers = np.zeros((len(starts), NUMBER_COUNT), dtype=np.float32)
    numbers[:, 0] = np.where(is_empty, 0, np.log(np.where(is_empty, 1, ages) + SMALLEST_SECONDS))
    numbers[:, 1] = np.where(is_empty, 0, np.log(np.where(is_empty, 1, durations) + SMALLEST_SECONDS))
    numbers[:, 2] = is_empty
    return numbers
