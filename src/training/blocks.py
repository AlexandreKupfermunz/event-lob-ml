"""Which blocks of messages the transformer reads, in which order.

Training: each session is cut in blocks, then the blocks of all the sessions are shuffled.
Example with a context of 4 and a first cut at 2: questions 2 to 5, 6 to 9, 10 to 13...
The first cut is drawn again at each pass, so the blocks are never the same.
Only a few messages at the start and at the end of a session are left out.

Validation: every message is measured once, with at least half a context of past.
Example with a context of 4: block 0 to 3 counts its 4 questions, block 2 to 5 counts only 4 and 5.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class ScoredBlock:
    """One validation block. Its questions before `first_scored` are read but not counted."""

    start: int
    first_scored: int


def draw_training_blocks(message_counts, context_length, seed, pass_number):
    """Blocks of one pass, shuffled. Returns [block, (session, start)]. Same seed and pass = same blocks."""
    generator = np.random.default_rng([seed, pass_number])
    blocks = []
    for session, message_count in enumerate(message_counts):
        first_start = int(generator.integers(0, context_length))
        starts = np.arange(first_start, message_count - context_length, context_length)
        blocks.append(np.stack([np.full(len(starts), session), starts], axis=1))
    blocks = np.concatenate(blocks)
    generator.shuffle(blocks)
    return blocks


def list_scored_blocks(message_count, context_length):
    """Blocks that count each question of a session exactly once. Question i = message i + 1."""
    question_count = message_count - 1
    if question_count < context_length:
        raise ValueError("The session is shorter than one block")
    half = context_length // 2
    blocks = [ScoredBlock(0, 0)]
    next_question = context_length
    while next_question < question_count:
        # The last block ends exactly at the end of the session.
        start = min(next_question - half, question_count - context_length)
        blocks.append(ScoredBlock(start, next_question - start))
        next_question = start + context_length
    return blocks
