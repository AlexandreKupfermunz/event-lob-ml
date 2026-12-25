"""Which blocks of messages an update reads, for each method.

The days are in order: the old days first, the new day last. Example with 100 blocks in the new day:
- naive:     the 100 new blocks
- replay:    the 100 new blocks + 100 old ones, shuffled together
- control:   100 old blocks, no new one. It trains as long as naive, but learns nothing new
- retrained: all the blocks of all the days
The old blocks are drawn again at each pass, without taking the same one twice in a pass.
"""

import numpy as np

from src.training.blocks import draw_training_blocks

NAIVE = "naive"
REPLAY = "replay"
CONTROL = "control"
RETRAINED = "retrained"
SHUFFLE_NUMBER = 1                   # so that the shuffle of replay has its own random numbers


def draw_new_blocks(message_counts, context_length, seed, pass_number):
    """All the blocks of the last day."""
    blocks = draw_training_blocks(message_counts[-1:], context_length, seed, pass_number)
    blocks[:, 0] = len(message_counts) - 1
    return blocks


def draw_old_blocks(message_counts, context_length, seed, pass_number, block_count):
    """Some blocks of the old days. They are already shuffled, so the first ones are a random draw."""
    blocks = draw_training_blocks(message_counts[:-1], context_length, seed, pass_number)
    if len(blocks) < block_count:
        raise ValueError("The old days have fewer blocks than the new day")
    return blocks[:block_count]


def draw_update_blocks(method, message_counts, context_length, seed, pass_number):
    """Blocks of one pass, in the order of the training. Returns [block, (day, start)]."""
    if method == RETRAINED:
        return draw_training_blocks(message_counts, context_length, seed, pass_number)
    new_blocks = draw_new_blocks(message_counts, context_length, seed, pass_number)
    if method == NAIVE:
        return new_blocks
    old_blocks = draw_old_blocks(message_counts, context_length, seed, pass_number, len(new_blocks))
    if method == CONTROL:
        return old_blocks
    if method == REPLAY:
        blocks = np.concatenate([new_blocks, old_blocks])
        np.random.default_rng([seed, pass_number, SHUFFLE_NUMBER]).shuffle(blocks)
        return blocks
    raise ValueError("Unknown method: " + method)
