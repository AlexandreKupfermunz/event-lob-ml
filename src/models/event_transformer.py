"""Causal transformer that predicts the next message.

1. Each field of a message has its own table of vectors. The vector of the message = their sum,
   plus a vector for its place in the sequence.
2. Each layer mixes a message with the messages before it, never with the ones after (causal attention).
3. The state after message t predicts the fields of message t + 1. One head per field.

With `chained_heads`, the head of a field also reads the fields of message t + 1 that come before it in
the list: the action first, then the side knowing the action, and so on. It never reads its own field or
a later one. Without it, every head reads the state only.

With `book_columns`, a small network also reads the levels of the book of each message, and adds its result
to the vector of the message. The book is read, never predicted.
"""

import dataclasses
import math

import torch
import torch.nn.functional as functional
from torch import nn

START_SPREAD = 0.02           # standard deviation of the first weights, usual value for transformers
LARGEST_BOOK_VALUE = 255


@dataclasses.dataclass(frozen=True)
class ModelSettings:
    """Size of the model."""

    width: int                # numbers in the vector of a message
    layer_count: int
    head_count: int           # attention heads in each layer
    context_length: int       # longest sequence of past messages
    chained_heads: bool
    book_columns: int = 0     # numbers that describe the book of a message, 0 = the model does not read it


class CausalAttention(nn.Module):
    """Each message chooses which past messages it reads."""

    def __init__(self, settings):
        super().__init__()
        if settings.width % settings.head_count != 0:
            raise ValueError("The width must be a multiple of the number of attention heads")
        self.head_count = settings.head_count
        self.to_query_key_value = nn.Linear(settings.width, 3 * settings.width)
        self.to_output = nn.Linear(settings.width, settings.width)

    def forward(self, states):
        """states: [sequence, message, width]."""
        sequence_count, length, width = states.shape
        joined = self.to_query_key_value(states)
        joined = joined.view(sequence_count, length, 3, self.head_count, width // self.head_count)
        query, key, value = joined.permute(2, 0, 3, 1, 4).unbind(0)
        # is_causal hides the messages that come later.
        mixed = functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.to_output(mixed.transpose(1, 2).reshape(sequence_count, length, width))


class Layer(nn.Module):
    """Attention between messages, then a small network on each message alone."""

    def __init__(self, settings):
        super().__init__()
        self.attention_norm = nn.LayerNorm(settings.width)
        self.attention = CausalAttention(settings)
        self.network_norm = nn.LayerNorm(settings.width)
        self.network = nn.Sequential(
            nn.Linear(settings.width, 4 * settings.width), nn.GELU(), nn.Linear(4 * settings.width, settings.width))

    def forward(self, states):
        """Each step adds something to the state, it does not replace it."""
        states = states + self.attention(self.attention_norm(states))
        return states + self.network(self.network_norm(states))


class BookNetwork(nn.Module):
    """Turns the levels of the book into one vector."""

    def __init__(self, column_count, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(column_count, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, book):
        """book: whole numbers from 0 to 255. The logarithm makes 1 against 2 as visible as 50 against 100."""
        return self.layers(torch.log1p(book.float()) / math.log1p(LARGEST_BOOK_VALUE))


class FieldHead(nn.Module):
    """Gives one score to each value of a field."""

    def __init__(self, width, value_count):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, value_count))

    def forward(self, states):
        """Scores before softmax."""
        return self.layers(states)


class EventTransformer(nn.Module):
    """input_sizes and target_sizes: {field: number of values}, in the order of the columns."""

    def __init__(self, settings, input_sizes, target_sizes):
        super().__init__()
        self.settings = settings
        self.target_names = list(target_sizes)
        self.input_tables = nn.ModuleList(
            [nn.Embedding(value_count, settings.width) for value_count in input_sizes.values()])
        self.place_table = nn.Embedding(settings.context_length, settings.width)
        self.layers = nn.ModuleList([Layer(settings) for _ in range(settings.layer_count)])
        self.heads = nn.ModuleList(
            [FieldHead(settings.width, value_count) for value_count in target_sizes.values()])
        self.known_tables = nn.ModuleList()
        if settings.chained_heads:
            # The last field is never read by another head.
            for value_count in list(target_sizes.values())[:-1]:
                self.known_tables.append(nn.Embedding(value_count, settings.width))
        self.apply(self._start_weights)
        # Built last: the other weights start with the same values as in a model without the book.
        if settings.book_columns > 0:
            self.book_network = BookNetwork(settings.book_columns, settings.width)
            self.book_network.apply(self._start_weights)

    @staticmethod
    def _start_weights(module):
        """Small random weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=START_SPREAD)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def read_messages(self, inputs, summaries=None):
        """State after each message. inputs: [sequence, message, input field], then the columns of the book.

        summaries: vectors of the older past, [sequence, summary, width]. Every message can read them. Only the
        states of the messages are returned.
        """
        if inputs.shape[2] != len(self.input_tables) + self.settings.book_columns:
            raise ValueError("The inputs do not have the right number of columns")
        places = torch.arange(inputs.shape[1], device=inputs.device)
        states = self.place_table(places).unsqueeze(0)
        for column, table in enumerate(self.input_tables):
            states = states + table(inputs[:, :, column])
        if self.settings.book_columns > 0:
            states = states + self.book_network(inputs[:, :, len(self.input_tables):])
        summary_count = 0
        if summaries is not None:
            summary_count = summaries.shape[1]
            states = torch.cat([summaries.to(states.dtype), states], dim=1)
        for layer in self.layers:
            states = layer(states)
        return states[:, summary_count:]

    def score_fields(self, states, targets):
        """Scores of each field of the next message. targets: [sequence, message, target field]."""
        scores = []
        for column, head in enumerate(self.heads):
            scores.append(head(states))
            if self.settings.chained_heads and column < len(self.known_tables):
                states = states + self.known_tables[column](targets[:, :, column])
        return scores

    def forward(self, inputs, targets):
        """Loss of each field, in nats. Shape [sequence, message, target field]."""
        scores = self.score_fields(self.read_messages(inputs), targets)
        losses = []
        for column, field_scores in enumerate(scores):
            loss = functional.cross_entropy(field_scores.flatten(0, 1).float(), targets[:, :, column].flatten(),
                                            reduction="none")
            losses.append(loss.view(targets.shape[:2]))
        return torch.stack(losses, dim=2)


def count_parameters(model):
    """Number of trained numbers."""
    return sum(weights.numel() for weights in model.parameters())
