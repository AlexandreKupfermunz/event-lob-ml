"""The transformer of phase 8 with new answers: up, down or neither, one answer per horizon (phase 9).

1. The transformer reads the last 2048 messages, as before. Only its state after the last one is used.
2. Each answer is one linear layer. It reads this state and the 5 features of version 0 (time, calendar,
   spread, barrier): the transformer does not know the barrier.
"""

import torch
from torch import nn

CLASS_COUNT = 3               # down, neither, up


class DecisionTransformer(nn.Module):
    """reader: an EventTransformer. feature_count: base features per horizon."""

    def __init__(self, reader, horizons, feature_count):
        super().__init__()
        # The heads that predict the next message are not used any more.
        reader.heads = nn.ModuleList()
        reader.known_tables = nn.ModuleList()
        self.reader = reader
        self.horizons = list(horizons)
        self.norm = nn.LayerNorm(reader.settings.width)
        self.answers = nn.ModuleList([nn.Linear(reader.settings.width + feature_count, CLASS_COUNT)
                                      for _ in self.horizons])
        for answer in self.answers:
            # Weights of 0: the first answer is 1/3 for each class.
            nn.init.zeros_(answer.weight)
            nn.init.zeros_(answer.bias)

    def forward(self, messages, features):
        """messages: [decision, message, field]. features: [decision, horizon, feature].

        Returns the scores before softmax: [decision, horizon, class].
        """
        state = self.norm(self.reader.read_messages(messages)[:, -1])
        scores = []
        for place, answer in enumerate(self.answers):
            scores.append(answer(torch.cat([state, features[:, place]], dim=1)))
        return torch.stack(scores, dim=1).float()

    def list_answer_modules(self):
        """The new parts, which learn faster than the transformer."""
        return [self.norm, self.answers]
