"""Short checks of the two transformers of phase 9 on this machine, before the long training."""

import copy
import time

import numpy as np
import torch

from src.training.device import CPU, wait_for_device
from src.training.price_finetuning import PriceFineTuning

EXAMPLE_COUNT = 32
HEART_STEPS = 60
HEART_RATE = 0.0003
SPEED_STEPS = 8
LARGEST_DIFFERENCE = 0.01             # between the scores of the CPU and those of the GPU, in float32
LARGEST_LOSS_SHARE = 0.5              # the last loss must be below this share of the first one


def build_short_config(config):
    """One training day and one week of controls: enough for the checks."""
    short = copy.deepcopy(config)
    short["training_weeks"] = config["training_weeks"][:1]
    short["finetuning"]["warm_up_steps"] = 1
    return short


def check_model(config, model_config, root, device):
    """Returns (difference with the CPU, first loss, last loss, seconds per step)."""
    run = PriceFineTuning(build_short_config(config), dict(model_config, transformer_learning_rate=HEART_RATE), root,
                          device)
    run.days = run.days[:1]
    run._load_validation = lambda: None
    run._load_training()
    generator = np.random.default_rng(1)
    count = len(run.training_classes[0])
    decisions = generator.integers(0, count, EXAMPLE_COUNT * (SPEED_STEPS + 1))
    examples = np.stack([np.zeros(len(decisions), dtype=np.int64), np.arange(len(decisions)) % 2, decisions], axis=1)
    fixed = examples[:EXAMPLE_COUNT]
    difference = compare_with_cpu(run, fixed[:4])
    losses = torch.stack([run._train_step(fixed, 0.0) for _ in range(HEART_STEPS)]).cpu().tolist()
    wait_for_device(device)
    start_time = time.time()
    for step in range(1, SPEED_STEPS + 1):
        run._train_step(examples[step * EXAMPLE_COUNT:(step + 1) * EXAMPLE_COUNT], 0.0)
    wait_for_device(device)
    return difference, losses[0], losses[-1], (time.time() - start_time) / SPEED_STEPS


def compare_with_cpu(run, examples):
    """Largest difference between the states of the last message on the two devices, in float32."""
    messages = run._collect_messages(examples)
    features = np.stack([run.training_features[day][decision] for day, _, decision in examples])
    # The first answers are 0 everywhere: random weights make a difference visible.
    with torch.no_grad():
        for answer in run.model.answers:
            answer.weight.normal_(std=0.1)
    results = []
    device = run.device
    for place in [CPU, device]:
        run.device = place
        run.model.to(place)
        with torch.no_grad():
            results.append(run._score(messages, features).float().cpu())
    return float((results[0] - results[1]).abs().max())


def count_steps_of_pass(config, session_count, seconds_per_session=82_000):
    """About how many steps one pass has. Normal and mirrored examples."""
    settings = config["finetuning"]
    return 2 * session_count * seconds_per_session // settings["seconds_between_decisions"] \
        // settings["decisions_per_step"]
