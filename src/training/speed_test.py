"""Measures the speed and the memory of the transformer on this machine, for several sizes.

The GPU works in the background: without `synchronize`, the clock would stop before the work is done.
"""

import dataclasses
import gc
import time

import numpy as np
import torch

from src.models.event_transformer import EventTransformer, ModelSettings, count_parameters
from src.training.sequences import cut_sequences, field_sizes, split_questions
from src.training.stream_fields import list_input_fields, list_target_fields

MPS = "mps"
PRECISIONS = {"float32": None, "bfloat16": torch.bfloat16}
BATCHES_KEPT = 8                      # different batches, so the model does not always see the same one
LARGEST_LOSS_DIFFERENCE = 1e-3        # in nats, between the CPU and the GPU in float32


@dataclasses.dataclass
class SpeedResult:
    """One line of the report. Empty numbers = the case did not run."""

    size_name: str
    parameter_count: int
    context_length: int
    batch_size: int
    precision: str
    training_speed: float = float("nan")      # messages predicted per second
    reading_speed: float = float("nan")       # without learning
    memory_gb: float = float("nan")
    problem: str = ""


def choose_device():
    """The Apple GPU when it exists."""
    if torch.backends.mps.is_available():
        return MPS
    return "cpu"


def wait_for_device(device):
    """Waits until the GPU has finished."""
    if device == MPS:
        torch.mps.synchronize()


def read_memory_gb(device):
    """Memory taken by PyTorch on the GPU. It keeps what it took, so this is close to the peak."""
    if device == MPS:
        return torch.mps.driver_allocated_memory() / 1e9
    return float("nan")


def free_memory(device):
    """Gives the memory of the last case back."""
    gc.collect()
    if device == MPS:
        torch.mps.empty_cache()


class SpeedTest:
    """Runs the cases one after the other, on real tokens."""

    def __init__(self, config, tokens, rows, vocabulary, device):
        self.config = config
        self.stream_name = config["stream"]
        self.tokens = tokens
        self.rows = rows
        self.device = device
        self.input_sizes = field_sizes(vocabulary, list_input_fields(self.stream_name))
        self.target_sizes = field_sizes(vocabulary, list_target_fields(self.stream_name))
        self.generator = np.random.default_rng(config["seed"])

    def build_model(self, size, context_length):
        """A new model with random weights, always the same ones."""
        torch.manual_seed(self.config["seed"])
        settings = ModelSettings(size["width"], size["layers"], size["heads"], context_length,
                                 self.config["chained_heads"])
        return EventTransformer(settings, self.input_sizes, self.target_sizes)

    def draw_batches(self, batch_size, context_length, device):
        """A few batches of random sequences."""
        batches = []
        for _ in range(BATCHES_KEPT):
            starts = self.generator.integers(0, len(self.rows) - context_length, batch_size)
            sequences = cut_sequences(self.tokens, self.rows, starts, context_length)
            batches.append(split_questions(sequences, self.stream_name, device))
        return batches

    def compute_loss(self, model, batch, precision):
        """Mean loss of a message."""
        dtype = PRECISIONS[precision]
        with torch.autocast(self.device, dtype=dtype, enabled=dtype is not None):
            losses = model(batch[0], batch[1])
        return losses.sum(dim=2).mean()

    def _time_steps(self, step, batches, seconds):
        """Repeats a step during some seconds. Returns (messages per second, last result)."""
        for number in range(self.config["warm_up_steps"]):
            result = step(batches[number % len(batches)])
        wait_for_device(self.device)
        start_time = time.perf_counter()
        step_count = 0
        elapsed = 0.0
        while elapsed < seconds:
            result = step(batches[step_count % len(batches)])
            wait_for_device(self.device)
            step_count = step_count + 1
            elapsed = time.perf_counter() - start_time
        message_count = step_count * batches[0][1].shape[0] * batches[0][1].shape[1]
        return message_count / elapsed, result

    def _build_training_step(self, model, precision):
        """One step of learning: loss, gradients, new weights."""
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config["learning_rate"])

        def training_step(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = self.compute_loss(model, batch, precision)
            loss.backward()
            optimizer.step()
            return loss.detach()

        return training_step

    def _measure(self, model, result):
        """Fills the numbers of a case."""
        batches = self.draw_batches(result.batch_size, result.context_length, self.device)
        training_step = self._build_training_step(model, result.precision)
        speed, loss = self._time_steps(training_step, batches, self.config["seconds_per_case"])
        result.memory_gb = read_memory_gb(self.device)
        if not torch.isfinite(loss):
            result.problem = "the loss is not a number"
            return
        result.training_speed = speed

        def reading_step(batch):
            with torch.no_grad():
                return self.compute_loss(model, batch, result.precision)

        result.reading_speed, _ = self._time_steps(reading_step, batches, self.config["seconds_per_case"] / 4)

    def run_case(self, size, context_length, messages_per_step, precision):
        """Measures one case. A lack of memory is written in the result, it does not stop the test."""
        batch_size = max(1, messages_per_step // context_length)
        model = self.build_model(size, context_length).to(self.device)
        result = SpeedResult(size["name"], count_parameters(model), context_length, batch_size, precision)
        try:
            self._measure(model, result)
        except RuntimeError as error:
            result.problem = str(error).splitlines()[0][:80]
        del model
        free_memory(self.device)
        return result

    def run_long_case(self, size, context_length, messages_per_step, precision, seconds, part_count):
        """Learns during some minutes without a break: a hot machine can be slower. One speed per part."""
        batch_size = max(1, messages_per_step // context_length)
        model = self.build_model(size, context_length).to(self.device)
        batches = self.draw_batches(batch_size, context_length, self.device)
        training_step = self._build_training_step(model, precision)
        speeds = []
        for _ in range(part_count):
            speed, _ = self._time_steps(training_step, batches, seconds / part_count)
            speeds.append(speed)
        del model
        free_memory(self.device)
        return speeds

    def check_device(self, size, context_length):
        """Is the GPU right? Returns a list of problems.

        1. Same loss as the CPU with the same weights. 2. The later messages do not change the earlier states.
        """
        problems = []
        cpu_model = self.build_model(size, context_length)
        cpu_batch = self.draw_batches(2, context_length, "cpu")[0]
        inputs = cpu_batch[0].to(self.device)
        targets = cpu_batch[1].to(self.device)
        with torch.no_grad():
            cpu_losses = cpu_model(cpu_batch[0], cpu_batch[1])
            model = cpu_model.to(self.device)
            losses = model(inputs, targets).cpu()
            difference = float((losses - cpu_losses).abs().max())
            if not difference < LARGEST_LOSS_DIFFERENCE:
                problems.append("the losses of the CPU and of the device differ by {:.6f}".format(difference))
            middle = context_length // 2
            changed_inputs = inputs.clone()
            changed_inputs[:, middle:] = 1
            states = model.read_messages(inputs)[:, :middle]
            changed_states = model.read_messages(changed_inputs)[:, :middle]
            difference = float((states - changed_states).abs().max())
            if not difference < LARGEST_LOSS_DIFFERENCE:
                problems.append("a state changes with the future by {:.6f}".format(difference))
        free_memory(self.device)
        return problems
