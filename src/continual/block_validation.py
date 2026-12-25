"""Measures a transformer on every message of one day, also by block of 15 minutes."""

import numpy as np

from src.continual.day_measure import DayMeasure
from src.evaluation.blocks import number_blocks
from src.training.message_validation import ValidationDay


class BlockValidationDay(ValidationDay):
    """The measure of phase 8, with the sums of each block of time."""

    def __init__(self, config, session, session_name):
        super().__init__(config, session, session_name, config["stream"])
        times = np.asarray(session.times)[session.rows.read_all()]
        self.block_numbers, self.block_places = np.unique(
            number_blocks(times, config["block_minutes"] * 60), return_inverse=True)
        self._empty_blocks()

    def _empty_blocks(self):
        """Starts a new measure."""
        self.block_counts = np.zeros((len(self.block_numbers), 2), dtype=np.int64)
        self.block_sums = np.zeros((len(self.block_numbers), 2))

    def _add_batch(self, bits, blocks, table, past_loss):
        """Adds the scored questions to the blocks of time too."""
        super()._add_batch(bits, blocks, table, past_loss)
        for block_bits, block in zip(bits, blocks):
            places = np.arange(block.start + block.first_scored, block.start + self.context_length) + 1
            cells = self.block_places[places] * 2 + self.is_event_start[places]
            losses = block_bits[block.first_scored:].sum(axis=1)
            shape = self.block_counts.shape
            self.block_counts += np.bincount(cells, minlength=self.block_counts.size).reshape(shape)
            self.block_sums += np.bincount(cells, weights=losses, minlength=self.block_sums.size).reshape(shape)

    def measure_day(self, model, device, precision):
        """Returns a DayMeasure, in bits."""
        self._empty_blocks()
        table, _ = self.measure(model, device, precision)
        return DayMeasure(table, self.block_numbers, self.block_counts, self.block_sums)
