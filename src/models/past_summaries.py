"""Turns each block of old messages into one learned vector.

1. Each field of a message has its own small table. The vector of the message = their sum.
2. A small network mixes the fields of the message ("a cancel" + "at the best price" + "on the bid").
3. A block = the mean and the largest value of its messages. Two blocks of different sizes can be compared.
4. The age, the duration and the place of the block are added.
The order of the messages inside a block is lost: it is a summary.
"""

import torch
from torch import nn

from src.models.event_transformer import START_SPREAD
from src.training.past_blocks import NUMBER_COUNT

PAD_ID = 0


class PastSummarizer(nn.Module):
    """input_sizes: number of values of each field that the transformer reads."""

    def __init__(self, input_sizes, layout, message_width, block_width, width):
        super().__init__()
        self.groups = self._group_blocks(layout)
        self.tables = nn.ModuleList([nn.Embedding(count, message_width) for count in input_sizes])
        self.network = nn.Sequential(nn.LayerNorm(message_width), nn.Linear(message_width, block_width), nn.GELU(),
                                     nn.Linear(block_width, block_width), nn.GELU())
        self.to_vector = nn.Linear(2 * block_width, width)
        self.numbers_to_vector = nn.Linear(NUMBER_COUNT, width)
        self.place_table = nn.Embedding(len(layout.block_sizes), width)
        self.apply(self._start_weights)

    @staticmethod
    def _group_blocks(layout):
        """Neighbours with the same size are computed together: [(first message, number of blocks, size)]."""
        groups = []
        for start, size in zip(layout.starts.tolist(), layout.block_sizes):
            if len(groups) > 0 and groups[-1][2] == size:
                first, count, _ = groups[-1]
                groups[-1] = (first, count + 1, size)
            else:
                groups.append((start, 1, size))
        return groups

    @staticmethod
    def _start_weights(module):
        """Small random weights, as in the transformer."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=START_SPREAD)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, tokens, numbers):
        """tokens: [decision, message, field]. numbers: [decision, block, 3]. Returns [decision, block, width]."""
        vectors = 0
        for column, table in enumerate(self.tables):
            vectors = vectors + table(tokens[:, :, column])
        # A missing message is empty in every field: it must not count.
        is_known = (tokens[:, :, 0] != PAD_ID).unsqueeze(2).float()
        vectors = self.network(vectors).float() * is_known
        parts = []
        for first, count, size in self.groups:
            shape = (tokens.shape[0], count, size, -1)
            block = vectors[:, first:first + count * size].reshape(shape)
            known = is_known[:, first:first + count * size].reshape(shape).sum(dim=2)
            mean = block.sum(dim=2) / known.clamp(min=1.0)
            parts.append(torch.cat([mean, block.amax(dim=2)], dim=2))
        places = torch.arange(numbers.shape[1], device=numbers.device)
        return (self.to_vector(torch.cat(parts, dim=1)) + self.numbers_to_vector(numbers)
                + self.place_table(places).unsqueeze(0))
