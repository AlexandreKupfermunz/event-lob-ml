"""Simple references for the next message: tables of counts. No neural network.

A table answers: "after this situation, how often did each value come?"
Example: 1,000 messages came after a C at the best price, 600 of them were an A. P(A) = 60%.

A situation can be rare, so each field has several levels, from general to precise. Each level is
mixed with the one before:
    P = (count + strength x P of the level before) / (total + strength)
Example, strength 20: seen 2 times, 2 times an A, and the level before says 40%.
P = (2 + 20 x 0.40) / (2 + 20) = 45%, and not 100%.
"""

import numpy as np

from src.tokenizer.fields import FIELD_COLUMNS

NOW = "now"              # field of the message to predict, already known because it comes earlier in the chain
PREVIOUS = "previous"    # field of the message before
LARGEST_TABLE = 40_000_000


class CountTable:
    """Counts of one field, for every value of its keys. A key = (NOW or PREVIOUS, field)."""

    def __init__(self, field, keys, vocabulary):
        self.column = FIELD_COLUMNS[field]
        self.value_count = vocabulary.id_count(field)
        self.keys = keys
        self.key_sizes = [vocabulary.id_count(key_field) for _, key_field in keys]
        self.cell_count = int(np.prod([self.value_count] + self.key_sizes))
        if self.cell_count > LARGEST_TABLE:
            raise ValueError("Table too large: {} {} ({:,} cells)".format(field, keys, self.cell_count))
        self.counts = np.zeros(self.cell_count, dtype=np.int64)
        self.totals = None

    def _find_situations(self, previous, now):
        """One number per situation."""
        situations = np.zeros(len(now), dtype=np.int64)
        for (source, key_field), size in zip(self.keys, self.key_sizes):
            if source == NOW:
                values = now[:, FIELD_COLUMNS[key_field]]
            else:
                values = previous[:, FIELD_COLUMNS[key_field]]
            situations *= size
            situations += values
        return situations

    def add(self, previous, now):
        """Counts more messages."""
        cells = self._find_situations(previous, now) * self.value_count + now[:, self.column]
        self.counts += np.bincount(cells, minlength=self.cell_count)

    def finish(self):
        """Call it once, after the last message."""
        self.totals = self.counts.reshape(-1, self.value_count).sum(axis=1)

    def mix(self, previous, now, lower_probabilities, strength):
        """Probability of what really came, mixed with the level before."""
        situations = self._find_situations(previous, now)
        counts = self.counts[situations * self.value_count + now[:, self.column]]
        return (counts + strength * lower_probabilities) / (self.totals[situations] + strength)


class CountModel:
    """One reference: a list of levels for every field.

    levels_by_field: {field: [keys of level 1, keys of level 2, ...]}
    """

    def __init__(self, levels_by_field, vocabulary, strength):
        self.field_names = list(levels_by_field)
        self.strength = strength
        self.tables = {}
        for place, (field, levels) in enumerate(levels_by_field.items()):
            self._check_chain(field, levels, self.field_names[:place])
            self.tables[field] = [CountTable(field, keys, vocabulary) for keys in levels]

    @staticmethod
    def _check_chain(field, levels, earlier_fields):
        """A field can only read the fields of the same message that come before it in the chain."""
        for keys in levels:
            for source, key_field in keys:
                if source == NOW and key_field not in earlier_fields:
                    raise ValueError(field + " cannot read " + key_field + ": it is not predicted yet")

    def add(self, previous, now):
        """Counts more training messages."""
        for tables in self.tables.values():
            for table in tables:
                table.add(previous, now)

    def finish(self):
        """Call it once, after the last training message."""
        for tables in self.tables.values():
            for table in tables:
                table.finish()

    def message_bits(self, previous, now):
        """Loss of each field of each message, in bits. Shape [message, field]."""
        bits = np.empty((len(now), len(self.field_names)))
        for place, field in enumerate(self.field_names):
            tables = self.tables[field]
            probabilities = np.full(len(now), 1 / tables[0].value_count)
            for table in tables:
                probabilities = table.mix(previous, now, probabilities, self.strength)
            bits[:, place] = -np.log2(probabilities)
        return bits
