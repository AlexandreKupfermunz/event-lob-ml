"""The transformer with summaries, with writers of price steps in the place of the direct answers."""

import torch
from torch import nn

from src.models.step_writer import StepWriter


class StepTransformer(nn.Module):
    """direct_model: a SummaryDecisionTransformer. Its answers are not used, everything else is."""

    def __init__(self, direct_model, writer_width):
        super().__init__()
        self.reader = direct_model.reader
        self.summarizer = direct_model.summarizer
        self.norm = direct_model.norm
        context_width = direct_model.answers[0].in_features
        self.writers = nn.ModuleList([StepWriter(context_width, writer_width) for _ in direct_model.horizons])

    def forward(self, messages, features, past_tokens, past_numbers):
        """What each writer knows about the past: [decision, horizon, context]."""
        summaries = self.summarizer(past_tokens, past_numbers)
        state = self.norm(self.reader.read_messages(messages, summaries)[:, -1])
        contexts = [torch.cat([state, features[:, place]], dim=1) for place in range(len(self.writers))]
        return torch.stack(contexts, dim=1).float()

    def list_answer_modules(self):
        """The new parts, which learn faster than the transformer."""
        return [self.norm, self.writers, self.summarizer]
