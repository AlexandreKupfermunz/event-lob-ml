"""Loss of a transformer on every message of one slot, by block of 15 minutes."""

import numpy as np
import torch

from src.continual.slot_blocks import list_slot_blocks
from src.evaluation.blocks import number_blocks
from src.tokenizer.fields import FIELD_COLUMNS
from src.training.device import use_precision
from src.training.message_validation import NATS_TO_BITS
from src.training.sequences import cut_sequences, split_questions


class SlotSums:
    """Sums of bits and numbers of messages: [block of time, 0 = other message or 1 = first of an event]."""

    def __init__(self, field_count):
        self.blocks = {}
        self.field_sums = np.zeros(field_count)

    def add(self, bits, numbers, is_event_start):
        """bits: [message, field]. numbers: block of time of each message."""
        self.field_sums += bits.sum(axis=0)
        losses = bits.sum(axis=1)
        for number in np.unique(numbers):
            if int(number) not in self.blocks:
                self.blocks[int(number)] = (np.zeros(2, dtype=np.int64), np.zeros(2))
            counts, sums = self.blocks[int(number)]
            for kind in [0, 1]:
                chosen = (numbers == number) & (is_event_start == kind)
                counts[kind] += int(chosen.sum())
                sums[kind] += float(losses[chosen].sum())

    def to_record(self, action):
        """Simple lists, for the files."""
        numbers = sorted(self.blocks)
        return {"version": action.version, "day": action.day, "slot": action.slot, "block_numbers": numbers,
                "counts": [self.blocks[number][0].tolist() for number in numbers],
                "sums": [self.blocks[number][1].tolist() for number in numbers],
                "field_sums": self.field_sums.tolist()}


def measure_slot(model, session, places, action, config, vocabulary, device):
    """Measures the messages of the places [first, end). Returns a record."""
    context_length = config["context"]
    batch_size = config["sequences_per_step"]
    blocks = list_slot_blocks(places[0], places[1], context_length)
    is_last_column = FIELD_COLUMNS["is_last_in_event"]
    yes = vocabulary.category_id("is_last_in_event", "yes")
    slot_sums = None
    model.eval()
    for first in range(0, len(blocks), batch_size):
        batch = blocks[first:first + batch_size]
        sequences = cut_sequences(session.tokens, session.rows, np.array([block.start for block in batch]),
                                  context_length, session.book)
        inputs, targets = split_questions(sequences, config["stream"], device)
        with torch.no_grad(), use_precision(device, config["precision"]):
            losses = model(inputs, targets)
        bits = losses.float().cpu().numpy().astype(np.float64) * NATS_TO_BITS
        if slot_sums is None:
            slot_sums = SlotSums(bits.shape[2])
        for block_bits, sequence, block in zip(bits, sequences, batch):
            rows = session.rows.read(block.start + 1, context_length)[block.first_scored:]
            numbers = number_blocks(np.asarray(session.times[rows]), config["block_minutes"] * 60)
            # A message starts an event if the message just before it ends one.
            is_event_start = (sequence[:-1, is_last_column] == yes)[block.first_scored:]
            slot_sums.add(block_bits[block.first_scored:], numbers, is_event_start.astype(np.int64))
    model.train()
    if slot_sums is None:
        raise ValueError("No message to measure: " + str(action))
    return slot_sums.to_record(action)
