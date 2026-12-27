"""Blocks of messages of one slot of 30 minutes. A place = number of a message in the stream. No PyTorch here."""

import datetime

import numpy as np

from src.continual.same_day_plan import slot_bounds
from src.training.blocks import ScoredBlock


def find_slot_places(session, day, slot, slot_minutes):
    """First place of the slot, and first place after it. The place 0 is [SESSION_START]: never in a slot."""
    first_row, end_row = np.searchsorted(session.times, slot_bounds(day, slot, slot_minutes))
    first_row = max(int(first_row), 1)
    end_row = max(int(end_row), first_row)
    return session.rows.count_before(first_row), session.rows.count_before(end_row)


def count_whole_blocks(message_count, context_length):
    """Blocks that a slot can always give, for any first cut. A block needs context_length + 1 messages."""
    return max(0, (message_count - context_length) // context_length)


def draw_slot_blocks(first_place, end_place, context_length, block_count, seed_numbers):
    """Starts of `block_count` blocks inside the slot, shuffled. The first cut moves at each draw."""
    generator = np.random.default_rng(seed_numbers)
    first_start = first_place + int(generator.integers(0, context_length))
    starts = np.arange(first_start, end_place - context_length, context_length)
    generator.shuffle(starts)
    if len(starts) < block_count:
        raise ValueError("The slot has not enough blocks")
    return starts[:block_count]


def seed_of_day(day):
    """A number for each date, for the random draws."""
    return datetime.date.fromisoformat(day).toordinal()


def list_slot_blocks(first_place, end_place, context_length):
    """Blocks that count each message of the slot once, with at least half a context of past.

    The past can be before the slot: these messages are known. Question i = message i + 1.
    """
    if end_place <= first_place:
        return []
    end_question = end_place - 1
    if end_question < context_length:
        raise ValueError("The slot is too close to the start of the session")
    blocks = []
    next_question = first_place - 1
    while next_question < end_question:
        # The last block ends exactly at the end of the slot.
        start = max(0, min(next_question - context_length // 2, end_question - context_length))
        blocks.append(ScoredBlock(start, next_question - start))
        next_question = start + context_length
    return blocks
