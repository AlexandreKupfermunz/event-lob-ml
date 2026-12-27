"""Measures a transformer on every message of one session."""

import datetime
import math

import numpy as np
import torch

from src.eda.day_windows import build_day_windows, build_window_names, label_times
from src.evaluation.token_loss import LossTable, find_event_starts
from src.tokenizer.fields import FIELD_COLUMNS, FIRST_VALUE_ID
from src.training.blocks import list_scored_blocks
from src.training.device import use_precision
from src.training.sequences import cut_sequences, split_questions
from src.training.stream_fields import list_target_fields

NATS_TO_BITS = 1 / math.log(2)


class PastLoss:
    """Mean loss of a message by number of messages already read. Every question of every block counts."""

    def __init__(self, context_length):
        self.sums = np.zeros(context_length)
        self.counts = np.zeros(context_length, dtype=np.int64)

    def add(self, message_bits):
        """message_bits: [block, place in the block]."""
        self.sums += message_bits.sum(axis=0)
        self.counts += len(message_bits)

    def mean(self, first, last):
        """Mean loss when the model has read between `first` and `last` messages, both included."""
        return float(self.sums[first - 1:last].sum() / self.counts[first - 1:last].sum())


class ValidationDay:
    """One session, with the market, the window and the event of each message."""

    def __init__(self, config, session, session_name, stream_name):
        """session: MessageSession (tokens, times, rows). The labels of the whole day stay in memory."""
        self.stream_name = stream_name
        self.session = session
        self.batch_size = config["sequences_per_step"]
        self.context_length = config["context"]
        self.window_names = build_window_names(config["windows"])
        self.market_names = session.vocabulary.market_names
        rows = session.rows.read_all()
        windows = build_day_windows(datetime.date.fromisoformat(session_name), config["windows"])
        self.windows = label_times(np.asarray(session.times)[rows], windows)
        self.is_event_start = find_event_starts(session.tokens, session.vocabulary)[rows]
        # [SESSION_START] has no market. It is never predicted, so its place is never used.
        self.markets = np.asarray(session.tokens[:, FIELD_COLUMNS["market"]])[rows].astype(np.int64) - FIRST_VALUE_ID
        self.blocks = list_scored_blocks(len(rows), self.context_length)

    def _read_sequences(self, blocks):
        """Messages of several blocks: [block, message, field]."""
        starts = np.array([block.start for block in blocks])
        return cut_sequences(self.session.tokens, self.session.rows, starts, self.context_length,
                             self.session.book)

    def _read_labels(self, block):
        """(market, window, is it the first of its event) of the scored messages of a block."""
        places = np.arange(block.start + block.first_scored, block.start + self.context_length) + 1
        return self.markets[places], self.windows[places], self.is_event_start[places]

    def _add_batch(self, bits, blocks, table, past_loss):
        """Adds the scored questions to the table, and all of them to the loss by length of the past."""
        past_loss.add(bits.sum(axis=2))
        for block_bits, block in zip(bits, blocks):
            table.add(block_bits[block.first_scored:], *self._read_labels(block))

    def measure(self, model, device, precision):
        """Returns (LossTable, PastLoss), in bits."""
        table = LossTable(list_target_fields(self.stream_name), self.market_names, self.window_names)
        past_loss = PastLoss(self.context_length)
        model.eval()
        for first in range(0, len(self.blocks), self.batch_size):
            blocks = self.blocks[first:first + self.batch_size]
            inputs, targets = split_questions(self._read_sequences(blocks), self.stream_name, device)
            with torch.no_grad(), use_precision(device, precision):
                losses = model(inputs, targets)
            bits = losses.float().cpu().numpy().astype(np.float64) * NATS_TO_BITS
            self._add_batch(bits, blocks, table, past_loss)
        model.train()
        return table, past_loss
