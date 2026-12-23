"""Which messages and which fields a next-message model sees.

NQ alone (or ES alone): the rows of one market, with the time since its own last message.
NQ + ES: all the rows, with the time since the last message of the merged stream.
Never both times in one model: `market_gap_ns` and `gap_ns` together would mix the two questions.
"""

import numpy as np

from src.tokenizer.fields import FIELD_NAMES, FIELD_ROLES, TARGET
from src.tokenizer.token_file import find_market_rows

MERGED = "NQ+ES"
MERGED_TIME_FIELD = "gap_ns"
MARKET_TIME_FIELD = "market_gap_ns"


def time_field(stream_name):
    """The only time between messages that this stream can use."""
    if stream_name == MERGED:
        return MERGED_TIME_FIELD
    return MARKET_TIME_FIELD


def list_input_fields(stream_name):
    """Fields that the model reads in the past messages."""
    if stream_name == MERGED:
        hidden_fields = [MARKET_TIME_FIELD]
    else:
        hidden_fields = [MERGED_TIME_FIELD, "market"]      # one market: its name says nothing
    return [name for name in FIELD_NAMES if name not in hidden_fields]


def list_target_fields(stream_name):
    """Fields of the next message to predict, in the order used by the chained predictions."""
    return [name for name in list_input_fields(stream_name) if FIELD_ROLES[name] == TARGET]


def find_stream_rows(tokens, vocabulary, stream_name):
    """Rows of the token file that belong to the stream."""
    if stream_name == MERGED:
        return np.arange(len(tokens))
    return find_market_rows(tokens, vocabulary, stream_name)
