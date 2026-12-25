"""Control of a long training: a fixed sample of blocks of several days, always the same.

The complete measure of 10 days takes about 12 minutes, and the training needs many controls. So each day
gives the same number of blocks, drawn once. Each day has the same weight, even if it has 3 times more messages.
Everything stays in memory: about 15 MB per day with 400 blocks.
"""

import dataclasses

import numpy as np

from src.training.blocks import ScoredBlock
from src.training.message_validation import ValidationDay

SAMPLE_SEED = 2026             # not the seed of the training: all the models have the same sample


@dataclasses.dataclass(frozen=True)
class SampledBlock(ScoredBlock):
    """A block, and its place in the sample."""

    number: int


def draw_sample(blocks, block_count, context_length, day_number):
    """Some of the blocks of a day, in the order of the day. All of them count half a context."""
    whole = [block for block in blocks if block.first_scored == context_length // 2]
    if len(whole) < block_count:
        raise ValueError("The day has only " + str(len(whole)) + " blocks, " + str(block_count) + " are needed")
    generator = np.random.default_rng([SAMPLE_SEED, day_number])
    chosen = np.sort(generator.choice(len(whole), block_count, replace=False))
    return [whole[place] for place in chosen]


class ValidationSample(ValidationDay):
    """The measure of a few blocks of each day. Same results as a ValidationDay: a table and a loss by past."""

    def __init__(self, config, sessions, stream_name):
        """sessions: (name, MessageSession) of each day, opened one after the other."""
        self.stream_name = stream_name
        self.batch_size = config["sequences_per_step"]
        self.context_length = config["context"]
        self.blocks = []
        self.labels = []
        sequences = []
        for day_number, (session_name, session) in enumerate(sessions):
            day = ValidationDay(config, session, session_name, stream_name)
            self.window_names = day.window_names
            self.market_names = day.market_names
            for block in draw_sample(day.blocks, config["validation_blocks_per_day"], self.context_length, day_number):
                self.blocks.append(SampledBlock(block.start, block.first_scored, len(self.blocks)))
                self.labels.append(day._read_labels(block))
                sequences.append(day._read_sequences([block])[0])
        self.sequences = np.stack(sequences)

    def _read_sequences(self, blocks):
        """Messages of several blocks, from the memory."""
        return self.sequences[[block.number for block in blocks]]

    def _read_labels(self, block):
        """Labels of the scored messages of a block, from the memory."""
        return self.labels[block.number]
