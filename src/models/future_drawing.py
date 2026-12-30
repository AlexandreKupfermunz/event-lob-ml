"""Draws many futures for each decision, then counts the barriers that are touched."""

import torch

from src.labels.price_steps import LINES_TO_BARRIER
from src.models.decision_inputs import DOWN, NEITHER, UP
from src.tokenizer.step_words import NOT_FINISHED, VALUES_PER_CASE

MOST_WORDS = 300                       # the longest real future has about 100 words
SMALLEST_SIZE = 1024
CLASS_COUNT = 3


class _Futures:
    """The futures that are not finished yet. One row per future."""

    def __init__(self, writer, contexts, future_count):
        memory, fixed_input = writer.start(contexts)
        count = len(contexts) * future_count
        empty = torch.zeros(count, dtype=torch.int64, device=contexts.device)
        self.rows = {
            "decision": torch.arange(len(contexts), device=contexts.device).repeat_interleave(future_count),
            "memory": memory.repeat_interleave(future_count, dim=0),
            "fixed_input": fixed_input.repeat_interleave(future_count, dim=0),
            "last_time": empty, "last_direction": empty, "last_overshoot": empty, "line": empty,
            "time_left": torch.ones(count, device=contexts.device),
            "is_open": torch.ones(count, dtype=torch.bool, device=contexts.device),
        }

    def __getitem__(self, name):
        return self.rows[name]

    def shrink(self, open_count):
        """Removes finished futures. Only a few sizes are possible: a GPU prepares its work for each new size."""
        size = len(self.rows["is_open"])
        new_size = size
        while new_size // 2 >= max(open_count, SMALLEST_SIZE):
            new_size = new_size // 2
        if new_size < size:
            is_open = self.rows["is_open"]
            order = torch.cat([torch.nonzero(is_open)[:, 0], torch.nonzero(~is_open)[:, 0]])[:new_size]
            self.rows = {name: values[order] for name, values in self.rows.items()}


def draw_case(scores, generator):
    """One case per row, with the probabilities of the scores."""
    limits = torch.cumsum(torch.softmax(scores, dim=1), dim=1)
    values = torch.rand((len(scores), 1), generator=generator, device=scores.device) * limits[:, -1:]
    return (limits <= values).sum(dim=1).clamp(max=scores.shape[1] - 1)


def draw_time_share(time_values, cases, generator):
    """A real time of each case: between two quantiles seen during the training weeks."""
    places = torch.rand(len(cases), generator=generator, device=cases.device) * (VALUES_PER_CASE - 1)
    lower = places.long().clamp(max=VALUES_PER_CASE - 2)
    first = time_values[cases, lower]
    second = time_values[cases, lower + 1]
    return first + (places - lower) * (second - first)


def draw_classes(writer, contexts, time_values, future_count, generator):
    """Number of futures that end down, neither, up: [decision, 3]."""
    futures = _Futures(writer, contexts, future_count)
    counts = torch.zeros(len(contexts) * CLASS_COUNT, device=contexts.device)
    for _ in range(MOST_WORDS):
        is_open = futures["is_open"]
        memory = writer.advance(futures["memory"], futures["fixed_input"], futures["last_time"],
                                futures["last_direction"], futures["last_overshoot"], futures["line"],
                                futures["time_left"])
        time = draw_case(writer.time_answer(memory), generator)
        direction = draw_case(writer.score_direction(memory, time), generator)
        overshoot = draw_case(writer.score_overshoot(memory, time, direction), generator)
        is_late = is_open & (time == NOT_FINISHED)
        is_step = is_open & (time != NOT_FINISHED)
        line = torch.where(is_step, futures["line"] + 2 * direction - 1, futures["line"])
        is_touched = is_step & (line.abs() == LINES_TO_BARRIER)

        classes = torch.full_like(line, NEITHER)
        classes = torch.where(is_touched & (line > 0), UP, classes)
        classes = torch.where(is_touched & (line < 0), DOWN, classes)
        counts.index_add_(0, futures["decision"] * CLASS_COUNT + classes, (is_late | is_touched).float())

        time = time.clamp(max=NOT_FINISHED - 1)
        share = draw_time_share(time_values, time, generator)
        futures.rows.update({
            "memory": memory, "last_time": time + 1, "last_direction": direction + 1, "last_overshoot": overshoot + 1,
            "line": line, "time_left": futures["time_left"] * (1 - share), "is_open": is_step & ~is_touched})
        open_count = int(futures["is_open"].sum())
        if open_count == 0:
            break
        futures.shrink(open_count)
    # A future that never ends does not touch a barrier.
    counts.index_add_(0, futures["decision"] * CLASS_COUNT + NEITHER, futures["is_open"].float())
    return counts.reshape(-1, CLASS_COUNT)


def counts_to_probabilities(counts):
    """Counts plus one future shared by the 3 classes, so that no probability is 0."""
    return (counts + 1 / CLASS_COUNT) / (counts.sum(dim=1, keepdim=True) + 1)
