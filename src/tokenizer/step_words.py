"""The words of the price steps.

One word = (time, direction, overshoot). Example: (time 12, up, overshoot 1).
- Time: case of the share of the time that is left. Case 0 = at once (same message as the step before).
  One more number means "not finished": no other line is touched before the horizon.
- Overshoot: 5 cases. 0 = exactly on the line. Then up to 0.25, 0.5 and 1 step past it, and more than 1.

When a word is written, its time must become a real number again. It is drawn among the times really seen in this
case during the training weeks. With the middle of the case, the futures would be too slow or too fast.
"""

import json

import numpy as np

TIME_CASES = 32
NOT_FINISHED = TIME_CASES              # number of the word "not finished", in the field of the time
OVERSHOOT_BOUNDS = [1e-6, 0.25, 0.5, 1.0]
OVERSHOOT_CASES = len(OVERSHOOT_BOUNDS) + 1
VALUES_PER_CASE = 101                  # quantiles kept to draw a time inside a case


class StepWords:
    """Cases of one horizon."""

    def __init__(self, time_bounds, time_values):
        """time_bounds: first value of the cases 1, 2... time_values: [case, quantile]."""
        self.time_bounds = np.asarray(time_bounds, dtype=np.float32)
        self.time_values = np.asarray(time_values, dtype=np.float32)
        if self.time_values.shape != (TIME_CASES, VALUES_PER_CASE):
            raise ValueError("Wrong table of times")

    @classmethod
    def fit(cls, time_shares):
        """Same number of steps in each case, except the case 0. Training weeks only."""
        positive = np.sort(time_shares[time_shares > 0])
        inner = np.quantile(positive, np.arange(1, TIME_CASES - 1) / (TIME_CASES - 1))
        bounds = np.concatenate([[positive[0]], inner]).astype(np.float32)
        cases = np.searchsorted(bounds, positive, side="right")
        values = [np.zeros(VALUES_PER_CASE)]
        for case in range(1, TIME_CASES):
            values.append(np.quantile(positive[cases == case], np.linspace(0, 1, VALUES_PER_CASE)))
        return cls(bounds, np.stack(values))

    def time_cases(self, time_shares):
        """Case of each time."""
        return np.searchsorted(self.time_bounds, time_shares, side="right").astype(np.uint8)

    @staticmethod
    def overshoot_cases(overshoots):
        """Case of each overshoot."""
        return np.searchsorted(OVERSHOOT_BOUNDS, overshoots, side="right").astype(np.uint8)


def write_words(words_by_horizon, note, path):
    """Saves the cases of every horizon."""
    content = {"note": note, "horizons": {}}
    for horizon, words in words_by_horizon.items():
        content["horizons"][str(horizon)] = {
            "time_bounds": [float(value) for value in words.time_bounds],
            "time_values": [[float(value) for value in row] for row in words.time_values]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content) + "\n", encoding="utf-8")


def read_words(path, horizons):
    """{horizon: StepWords}."""
    content = json.loads(path.read_text(encoding="utf-8"))
    return {horizon: StepWords(**content["horizons"][str(horizon)]) for horizon in horizons}
