"""The words of the training decisions, ready for the writers."""

import numpy as np
import torch

from src.labels.price_steps import LINES_TO_BARRIER
from src.labels.step_file import read_session_steps
from src.models.step_writer import WordBatch
from src.tokenizer.step_words import NOT_FINISHED, StepWords
from src.training.decision_rows import keep_training_decisions

INTEGER_FIELDS = ["times", "directions", "overshoots", "lines"]


def fit_words(config, session_names, horizon, root):
    """Cases of one horizon, from some sessions."""
    parts = []
    for session_name in session_names:
        steps = read_session_steps(config, session_name, horizon, root)
        kept = keep_training_decisions(steps.times_ns, config["seconds_between_fitted_decisions"])
        parts.append(steps.time_shares[np.repeat(kept, steps.counts)])
    return StepWords.fit(np.concatenate(parts))


class DecisionWords:
    """Words of some decisions of one session, at one horizon. All the words are in one long row."""

    def __init__(self, steps, words, times_ns):
        places = np.minimum(np.searchsorted(steps.times_ns, times_ns), len(steps.times_ns) - 1)
        if not np.array_equal(steps.times_ns[places], times_ns):
            raise ValueError("A decision has no steps")
        ends = np.cumsum(steps.counts)
        self.starts = (ends - steps.counts)[places]
        self.counts = steps.counts[places]
        self.is_finished = np.abs(steps.last_lines()[places]) == LINES_TO_BARRIER
        self.is_up = steps.is_up
        self.times = words.time_cases(steps.time_shares)
        self.overshoots = words.overshoot_cases(steps.overshoots)
        self.time_shares = steps.time_shares

    def read(self, decision, is_mirrored):
        """The fields of the words of one decision. is_mirrored = 1: up and down exchanged."""
        chosen = slice(self.starts[decision], self.starts[decision] + self.counts[decision])
        directions = self.is_up[chosen].astype(np.int64)
        if is_mirrored == 1:
            directions = 1 - directions
        times = self.times[chosen].astype(np.int64)
        overshoots = self.overshoots[chosen].astype(np.int64)
        lines = np.concatenate([[0], np.cumsum(2 * directions - 1)])
        time_left = np.concatenate([[1.0], np.cumprod(1 - self.time_shares[chosen].astype(np.float64))])
        if self.is_finished[decision]:
            return {"times": times, "directions": directions, "overshoots": overshoots, "lines": lines[:-1],
                    "time_left": time_left[:-1]}
        # One word more. Its direction and its overshoot have no meaning and do not count.
        return {"times": np.append(times, NOT_FINISHED), "directions": np.append(directions, 0),
                "overshoots": np.append(overshoots, 0), "lines": lines, "time_left": time_left}


def build_word_batch(rows, device):
    """rows: results of `DecisionWords.read`. The short rows are filled with empty words."""
    longest = max(len(row["times"]) for row in rows)
    # Lengths of 8, 16, 24... A GPU prepares its work for each new size.
    longest = -(-longest // 8) * 8
    arrays = {name: np.zeros((len(rows), longest), dtype=np.int64) for name in INTEGER_FIELDS}
    arrays["time_left"] = np.zeros((len(rows), longest), dtype=np.float32)
    arrays["is_word"] = np.zeros((len(rows), longest), dtype=np.float32)
    for place, row in enumerate(rows):
        length = len(row["times"])
        for name in INTEGER_FIELDS + ["time_left"]:
            arrays[name][place, :length] = row[name]
        arrays["is_word"][place, :length] = 1
    return WordBatch(**{name: torch.from_numpy(values).to(device) for name, values in arrays.items()})
