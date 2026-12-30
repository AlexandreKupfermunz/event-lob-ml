"""Checks before the long training of the price steps.

1. A writer that knows nothing about the market must give back the shares of the labels. If it does not, the way of
   writing is wrong, and the transformer would be blamed for it.
2. The complete model gives the same losses on the CPU and on the GPU, learns a few decisions by heart, and its speed.
"""

import time

import numpy as np
import torch

from src.labels.step_file import read_session_steps
from src.models.future_drawing import counts_to_probabilities, draw_classes
from src.models.step_writer import StepWriter
from src.tokenizer.step_words import read_words
from src.training.decision_rows import keep_training_decisions
from src.training.device import CPU, wait_for_device
from src.training.price_check import EXAMPLE_COUNT, HEART_RATE, SPEED_STEPS, build_short_config
from src.training.price_days import TRAINING, list_sessions
from src.training.step_finetuning import StepFineTuning
from src.training.step_words_data import DecisionWords, build_word_batch

EMPTY_CONTEXT = 4
FUTURES_PER_ROW = 1000
HEART_STEPS = 150
LARGEST_LOSS_DIFFERENCE = 0.002        # nats per word, CPU against GPU, in float32
LARGEST_HEART_SHARE = 0.6              # the loss of a few decisions must fall below this share


def share_loss(real, written):
    """What is lost, in skill, when `written` is used in the place of the real shares."""
    naive_loss = -np.sum(real * np.log(real))
    return float(np.sum(real * np.log(real / written)) / naive_loss)


class EmptyWriter:
    """A writer trained with an empty context, on the decisions of the training weeks."""

    def __init__(self, config, horizon, root, device):
        self.settings = config["empty_check"]
        self.device = device
        words = read_words(root / config["words_path"], [horizon])[horizon]
        self.time_values = torch.from_numpy(words.time_values).to(device)
        self.days = []
        self.classes = []
        for session_name in list_sessions(config, TRAINING):
            steps = read_session_steps(config, session_name, horizon, root)
            kept = keep_training_decisions(steps.times_ns, config["seconds_between_fitted_decisions"])
            self.days.append(DecisionWords(steps, words, steps.times_ns[kept]))
            self.classes.append(steps.labels()[kept] + 1)
        torch.manual_seed(self.settings["seed"])
        self.writer = StepWriter(EMPTY_CONTEXT, config["writer"]["width"]).to(device)

    def train(self):
        """Returns the last losses, in nats per word."""
        count = self.settings["decisions_per_step"]
        examples = np.concatenate([np.stack([np.full(len(day.counts), number), np.arange(len(day.counts))], axis=1)
                                   for number, day in enumerate(self.days)])
        generator = np.random.default_rng(self.settings["seed"])
        optimizer = torch.optim.AdamW(self.writer.parameters(), lr=self.settings["learning_rate"])
        rates = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.settings["steps"])
        losses = []
        for _ in range(self.settings["steps"]):
            chosen = examples[generator.integers(0, len(examples), count)]
            words = build_word_batch([self.days[day].read(decision, 0) for day, decision in chosen], self.device)
            context = torch.zeros((count, EMPTY_CONTEXT), device=self.device)
            loss = self.writer.word_losses(context, words).sum() / words.is_word.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.writer.parameters(), 1.0)
            optimizer.step()
            rates.step()
            losses.append(loss.detach())
        return float(torch.stack(losses[-200:]).mean())

    def compare_shares(self):
        """(real shares, written shares) of down, neither, up."""
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.settings["seed"])
        counts = torch.zeros((1, 3), device=self.device)
        rows = 100
        with torch.no_grad():
            for _ in range(self.settings["futures"] // (rows * FUTURES_PER_ROW)):
                context = torch.zeros((rows, EMPTY_CONTEXT), device=self.device)
                counts += draw_classes(self.writer, context, self.time_values, FUTURES_PER_ROW,
                                       generator).sum(dim=0, keepdim=True)
        real = np.bincount(np.concatenate(self.classes), minlength=3)
        return real / real.sum(), counts_to_probabilities(counts)[0].cpu().numpy().astype(np.float64)


def check_complete_model(config, root, device):
    """Returns a dictionary with the results of the check 2."""
    short = build_short_config(config)
    model_config = dict(short["finetuning"]["models"][0], transformer_learning_rate=HEART_RATE)
    run = StepFineTuning(short, model_config, root, device)
    run.days = run.days[:1]
    run._load_validation = lambda: None
    run._load_training()
    count = len(run.training_classes[0])
    decisions = np.random.default_rng(1).integers(0, count, EXAMPLE_COUNT * (SPEED_STEPS + 1))
    examples = np.stack([np.zeros(len(decisions), dtype=np.int64), np.arange(len(decisions)) % 2, decisions], axis=1)
    fixed = examples[:EXAMPLE_COUNT]
    difference = _compare_with_cpu(run, fixed[:4])
    losses = torch.stack([run._train_step(fixed, 0.0) for _ in range(HEART_STEPS)]).cpu().tolist()
    wait_for_device(device)
    start_time = time.time()
    for step in range(1, SPEED_STEPS + 1):
        run._train_step(examples[step * EXAMPLE_COUNT:(step + 1) * EXAMPLE_COUNT], 0.0)
    wait_for_device(device)
    training_seconds = (time.time() - start_time) / SPEED_STEPS
    seconds = {}
    for name, places in [("futures_per_control", [0, 1]), ("futures", [0])]:
        run.future_count = model_config["writer"][name]
        run.drawn_places = places
        batch = np.sort(decisions[:EXAMPLE_COUNT])
        start_time = time.time()
        for _ in range(2):
            run._predict(_FixedMessages(run, batch), run.training_features[0][batch])
        seconds[name] = (time.time() - start_time) / 2
    return {"difference": difference, "first_loss": losses[0], "last_loss": losses[-1],
            "training_seconds": training_seconds, "prediction_seconds": seconds}


class _FixedMessages:
    """The same decisions, whatever is asked."""

    def __init__(self, run, decisions):
        self.run = run
        self.decisions = decisions

    def read(self, places, is_mirrored):
        """Messages of the chosen decisions of the first training day."""
        return self.run.training_messages[0].read(self.decisions[places], is_mirrored)


def _compare_with_cpu(run, examples):
    """Difference of the loss per word between the two devices, in float32."""
    device = run.device
    precision = run.config["precision"]
    run.config["precision"] = "float32"
    # The first answers are 0 everywhere: random weights make a difference visible.
    with torch.no_grad():
        for writer in run.model.writers:
            for answer in [writer.time_answer, writer.direction_answer, writer.overshoot_answer]:
                answer.weight.normal_(std=0.1)
    losses = []
    for place in [CPU, device]:
        run.device = place
        run.model.to(place)
        with torch.no_grad():
            losses.append(float(run._compute_loss(examples)))
    run.config["precision"] = precision
    return abs(losses[0] - losses[1])
