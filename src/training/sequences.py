"""Cuts sequences of messages for the transformer.

A sequence of N + 1 messages gives N questions: read messages 1 to t, predict message t + 1.
All the messages come from one session, so a sequence never crosses two sessions.
"""

import numpy as np
import torch

from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES
from src.training.stream_fields import list_input_fields, list_target_fields


def field_sizes(vocabulary, field_names):
    """{field: number of values}."""
    return {name: vocabulary.id_count(name) for name in field_names}


def cut_sequences(tokens, rows, starts, context_length, book=None):
    """Sequences of context_length + 1 messages. rows: StreamRows. starts: places of the first messages.

    Shape [sequence, message, field]. With a SessionBook, the columns of the book come after the fields.
    """
    if np.max(starts) + context_length + 1 > len(rows):
        raise ValueError("A sequence goes after the end of the session")
    sequences = []
    for start in starts:
        sequence_rows = rows.read(int(start), context_length + 1)
        block = np.asarray(tokens[sequence_rows[0]:sequence_rows[-1] + 1])
        sequence = block[sequence_rows - sequence_rows[0]]
        if book is not None:
            sequence = np.concatenate([sequence, book.read(sequence_rows)], axis=1)
        sequences.append(sequence)
    return np.stack(sequences)


def split_questions(sequences, stream_name, device):
    """Returns (inputs, targets). The targets are one message later than the inputs.

    The columns of the book, if there are some, are read but never predicted.
    """
    input_columns = [FIELD_COLUMNS[name] for name in list_input_fields(stream_name)]
    input_columns += list(range(len(FIELD_NAMES), sequences.shape[2]))
    target_columns = [FIELD_COLUMNS[name] for name in list_target_fields(stream_name)]
    # The files use one byte per number, PyTorch needs larger integers.
    inputs = torch.from_numpy(sequences[:, :-1, input_columns].astype(np.int32)).to(device)
    targets = torch.from_numpy(sequences[:, 1:, target_columns].astype(np.int64)).to(device)
    return inputs, targets
