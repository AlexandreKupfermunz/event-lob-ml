"""A small network that writes the future of the price, one step after the other.

At each word, it knows:
- what the transformer has read (the context, always the same during the writing),
- the words already written (its memory, a GRU written by hand: simple products, the same on every device),
- the line of the price now, and the share of the time that is left.
It gives the probabilities of the next word in 3 answers, one after the other: the time (or "not finished"), then
the direction knowing the time, then the overshoot knowing the two.
"""

import dataclasses

import torch
import torch.nn.functional as functional
from torch import nn

from src.labels.price_steps import LINES_TO_BARRIER
from src.tokenizer.step_words import NOT_FINISHED, OVERSHOOT_CASES, TIME_CASES

LINE_COUNT = 2 * LINES_TO_BARRIER + 1
DIRECTION_COUNT = 2                    # 0 = down, 1 = up
NO_WORD = 0                            # before the first word. A real word is its number + 1.
TIME_NUMBERS = 3
SMALLEST_TIME = 0.0001


@dataclasses.dataclass
class WordBatch:
    """The real words of some decisions: [decision, word]. The end of a short row is empty (is_word = 0)."""

    times: torch.Tensor           # the last word can be NOT_FINISHED
    directions: torch.Tensor
    overshoots: torch.Tensor
    lines: torch.Tensor           # before the word, from -4 to 4
    time_left: torch.Tensor       # before the word, from 1 to 0
    is_word: torch.Tensor


class StepWriter(nn.Module):
    """One horizon."""

    def __init__(self, context_width, width):
        super().__init__()
        self.read_context = nn.Linear(context_width, width)
        self.start_memory = nn.Linear(context_width, width)
        self.time_table = nn.Embedding(TIME_CASES + 1, width)
        self.direction_table = nn.Embedding(DIRECTION_COUNT + 1, width)
        self.overshoot_table = nn.Embedding(OVERSHOOT_CASES + 1, width)
        self.line_table = nn.Embedding(LINE_COUNT, width)
        self.read_time_left = nn.Linear(TIME_NUMBERS, width)
        self.from_word = nn.Linear(width, 3 * width)
        self.from_memory = nn.Linear(width, 3 * width)
        self.time_answer = nn.Linear(width, TIME_CASES + 1)
        self.chosen_time = nn.Embedding(TIME_CASES + 1, width)
        self.chosen_direction = nn.Embedding(DIRECTION_COUNT, width)
        self.mix = nn.Linear(width, width)
        self.direction_answer = nn.Linear(width, DIRECTION_COUNT)
        self.overshoot_answer = nn.Linear(width, OVERSHOOT_CASES)
        for answer in [self.time_answer, self.direction_answer, self.overshoot_answer]:
            # Weights of 0: at the start, every word has the same probability.
            nn.init.zeros_(answer.weight)
            nn.init.zeros_(answer.bias)

    def start(self, context):
        """Memory before the first word, and the part of the inputs that does not change."""
        return torch.tanh(self.start_memory(context)), self.read_context(context)

    def advance(self, memory, fixed_input, last_time, last_direction, last_overshoot, line, time_left):
        """New memory after the last word. The numbers of the last word are + 1, and 0 = no word yet."""
        numbers = torch.stack([time_left, torch.sqrt(time_left), torch.log(time_left + SMALLEST_TIME) / 4], dim=1)
        word = (fixed_input + self.time_table(last_time) + self.direction_table(last_direction)
                + self.overshoot_table(last_overshoot) + self.line_table(line + LINES_TO_BARRIER)
                + self.read_time_left(numbers))
        word_reset, word_update, word_new = self.from_word(word).chunk(3, dim=1)
        memory_reset, memory_update, memory_new = self.from_memory(memory).chunk(3, dim=1)
        reset = torch.sigmoid(word_reset + memory_reset)
        update = torch.sigmoid(word_update + memory_update)
        new = torch.tanh(word_new + reset * memory_new)
        return update * memory + (1 - update) * new

    def score_direction(self, memory, time):
        """Scores of down and up, when the time is known."""
        return self.direction_answer(functional.gelu(self.mix(memory + self.chosen_time(time))))

    def score_overshoot(self, memory, time, direction):
        """Scores of the 5 overshoots, when the time and the direction are known."""
        known = self.chosen_time(time) + self.chosen_direction(direction)
        return self.overshoot_answer(functional.gelu(self.mix(memory + known)))

    def word_losses(self, context, words):
        """Total loss of the real words, in nats: [time, direction, overshoot]."""
        memory, fixed_input = self.start(context)
        last_time = torch.zeros_like(words.times[:, 0])
        last_direction = last_time
        last_overshoot = last_time
        memories = []
        for place in range(words.times.shape[1]):
            memory = self.advance(memory, fixed_input, last_time, last_direction, last_overshoot,
                                  words.lines[:, place], words.time_left[:, place])
            memories.append(memory)
            # The time NOT_FINISHED is always the last word: it is never read again.
            last_time = words.times[:, place].clamp(max=TIME_CASES - 1) + 1
            last_direction = words.directions[:, place] + 1
            last_overshoot = words.overshoots[:, place] + 1
        memory = torch.stack(memories, dim=1).flatten(0, 1)
        times, directions, overshoots = [part.flatten() for part in [words.times, words.directions,
                                                                      words.overshoots]]
        is_word = words.is_word.flatten()
        is_step = is_word * (times != NOT_FINISHED)
        time_loss = functional.cross_entropy(self.time_answer(memory), times, reduction="none")
        direction_loss = functional.cross_entropy(self.score_direction(memory, times), directions, reduction="none")
        overshoot_loss = functional.cross_entropy(self.score_overshoot(memory, times, directions), overshoots,
                                                  reduction="none")
        return torch.stack([(time_loss * is_word).sum(), (direction_loss * is_step).sum(),
                            (overshoot_loss * is_step).sum()])
