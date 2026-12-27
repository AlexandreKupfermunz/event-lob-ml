"""Can the model learn a small piece by heart? If not, something in the training is broken.

A few sequences are shown again and again. The loss must fall close to 0. This says nothing about the
quality of the model on other messages.
"""

import numpy as np
import torch

from src.training.device import use_precision
from src.training.message_validation import NATS_TO_BITS
from src.training.optimizer import build_optimizer, learn_from_loss
from src.training.pretraining_run import MessageSession, build_model
from src.training.sequences import cut_sequences, split_questions


def learn_by_heart(config, size, device, precision, project_root):
    """Returns the losses in bits, one per step."""
    check = config["memory_check"]
    session = MessageSession(config, config["training"][0], project_root)
    model = build_model(config, size, session.vocabulary).to(device)
    optimizer = build_optimizer(model, check["learning_rate"], 0.0)
    generator = np.random.default_rng(config["seed"])
    starts = generator.integers(0, len(session.rows) - check["context"], check["sequences"])
    sequences = cut_sequences(session.tokens, session.rows, starts, check["context"], session.book)
    inputs, targets = split_questions(sequences, config["stream"], device)
    losses = []
    for _ in range(check["steps"]):
        with use_precision(device, precision):
            loss = model(inputs, targets).sum(dim=2).mean()
        learn_from_loss(model, optimizer, loss, check["learning_rate"], config["largest_gradient"])
        losses.append(loss.detach())
    return (torch.stack(losses).cpu().double() * NATS_TO_BITS).tolist()
