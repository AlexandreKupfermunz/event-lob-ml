"""How the weights change: AdamW, a warm-up, then a slow decrease of the learning rate."""

import math

import torch


def build_optimizer(model, learning_rate, weight_decay):
    """Weight decay pulls the weights towards 0. It is used only on the matrices of the layers and heads."""
    decayed = []
    free = []
    for module in model.modules():
        for name, weights in module.named_parameters(recurse=False):
            if isinstance(module, torch.nn.Linear) and name == "weight":
                decayed.append(weights)
            else:
                free.append(weights)
    groups = [{"params": decayed, "weight_decay": weight_decay}, {"params": free, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=learning_rate)


def find_learning_rate(config, step, progress):
    """Learning rate of a step. progress: share of the longest training possible, from 0 to 1.

    Example with 0.001: it climbs from 0 to 0.001 during the warm-up, then follows a half cosine down to
    0.0001 at the last pass.
    """
    highest = config["learning_rate"]
    lowest = highest * config["last_learning_rate_share"]
    rate = lowest + (highest - lowest) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    if step < config["warm_up_steps"]:
        rate = rate * (step + 1) / config["warm_up_steps"]
    return rate


def learn_from_loss(model, optimizer, loss, learning_rate, largest_gradient):
    """One step: gradients, limit on their size, new weights."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), largest_gradient)
    optimizer.step()
