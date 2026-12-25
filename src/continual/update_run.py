"""One training of phase 10: an update of a model, or a full retraining from random weights.

`last.pt`   everything needed to go on after a stop.
`final.pt`  the weights after the last pass.
No day is measured here, so no day can stop the training or choose the weights.
"""

import dataclasses
import hashlib
import time

import numpy as np
import torch

from src.continual.update_blocks import draw_update_blocks
from src.training.message_validation import NATS_TO_BITS
from src.training.optimizer import build_optimizer, find_learning_rate
from src.training.pretraining_run import LAST_FILE, build_model, learn_from_blocks, load_file, save_file

FINAL_FILE = "final.pt"
STEPS_BETWEEN_READS = 200
SHARED_SETTINGS = ["stream", "context", "chained_heads", "sequences_per_step", "precision", "weight_decay",
                   "largest_gradient", "last_learning_rate_share"]


@dataclasses.dataclass(frozen=True)
class UpdatePlan:
    """What to train. `days`: the old days first, the new day last. `start_path` None = random weights."""

    name: str
    method: str
    days: list
    learning_rate: float
    passes: int
    warm_up_steps: int
    seed: int
    size: dict
    start_path: str


def fingerprint(path):
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_plan(config, plan, project_root):
    """Everything that defines the training. A save of another training is refused."""
    description = dataclasses.asdict(plan)
    for name in SHARED_SETTINGS:
        description[name] = config[name]
    description["vocabulary_sha256"] = fingerprint(project_root / config["vocabulary_path"])
    if plan.start_path is not None:
        description["start_sha256"] = fingerprint(project_root / plan.start_path)
    return description


class UpdateRun:
    """The training of one plan."""

    def __init__(self, config, plan, sessions, project_root, device):
        """sessions: the MessageSession of each day of the plan, in the same order."""
        self.plan = plan
        self.sessions = sessions
        self.device = device
        self.settings = {name: config[name] for name in SHARED_SETTINGS}
        self.settings.update({"learning_rate": plan.learning_rate, "warm_up_steps": plan.warm_up_steps,
                              "seed": plan.seed})
        self.steps_between_saves = config["steps_between_saves"]
        self.folder = project_root / config["checkpoint_dir"] / plan.name
        self.description = describe_plan(config, plan, project_root)
        self.model = build_model(self.settings, plan.size, sessions[0].vocabulary)
        if plan.start_path is not None:
            self.model.load_state_dict(load_file(project_root / plan.start_path)["model"])
        self.model.to(device)
        self.optimizer = build_optimizer(self.model, plan.learning_rate, config["weight_decay"])
        self.pass_number = 0
        self.next_step_of_pass = 0
        self.step = 0
        self.training_seconds = 0.0
        self.history = []

    def is_finished(self):
        """True after the last pass."""
        return self.pass_number == self.plan.passes

    def restore(self):
        """Goes on from the last save. Returns False if there is none."""
        path = self.folder / LAST_FILE
        if not path.exists():
            return False
        saved = load_file(path)
        if saved["description"] != self.description:
            raise ValueError("This folder has a training with other settings: " + str(self.folder))
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        for name in ["pass_number", "next_step_of_pass", "step", "training_seconds", "history"]:
            setattr(self, name, saved[name])
        return True

    def _save(self):
        """Saves everything needed to go on, and the final weights at the end."""
        content = {"description": self.description, "model": self.model.state_dict(), "step": self.step,
                   "training_seconds": self.training_seconds, "history": self.history}
        if self.is_finished():
            save_file(content, self.folder / FINAL_FILE)
        content["optimizer"] = self.optimizer.state_dict()
        content["pass_number"] = self.pass_number
        content["next_step_of_pass"] = self.next_step_of_pass
        save_file(content, self.folder / LAST_FILE)

    def _read_losses(self, waiting_losses, steps_of_pass):
        """Reads a group of losses. Reading stops the GPU, so it is not done at each step."""
        loss = float(torch.stack(waiting_losses).cpu().double().mean()) * NATS_TO_BITS
        if not np.isfinite(loss):
            raise RuntimeError("The loss is not a number any more. The last save is still good.")
        self.history.append({"step": self.step, "training_bits": loss})
        print("\r  {}  step {:,} of {:,}  loss {:.3f}   ".format(
            self.plan.name, self.step, steps_of_pass * self.plan.passes, loss), end="", flush=True)

    def _train_step(self, blocks, steps_of_pass):
        """Learns from one batch."""
        progress = (self.pass_number + self.next_step_of_pass / steps_of_pass) / self.plan.passes
        learning_rate = find_learning_rate(self.settings, self.step, progress)
        loss = learn_from_blocks(self.model, self.optimizer, self.sessions, blocks, self.settings, learning_rate,
                                 self.device)
        self.step = self.step + 1
        self.next_step_of_pass = self.next_step_of_pass + 1
        return loss

    def _run_pass(self):
        """Trains until the end of the pass, with a save from time to time."""
        batch_size = self.settings["sequences_per_step"]
        blocks = draw_update_blocks(self.plan.method, [len(session.rows) for session in self.sessions],
                                    self.settings["context"], self.plan.seed, self.pass_number)
        # The blocks of a last batch that is not full are left out.
        steps_of_pass = len(blocks) // batch_size
        waiting_losses = []
        start_time = time.time()
        while self.next_step_of_pass < steps_of_pass:
            first = self.next_step_of_pass * batch_size
            waiting_losses.append(self._train_step(blocks[first:first + batch_size], steps_of_pass))
            is_end = self.next_step_of_pass == steps_of_pass
            must_save = self.step % self.steps_between_saves == 0
            if len(waiting_losses) == STEPS_BETWEEN_READS or is_end or must_save:
                self._read_losses(waiting_losses, steps_of_pass)
                waiting_losses = []
            if must_save and not is_end:
                self.training_seconds += time.time() - start_time
                self._save()
                start_time = time.time()
        self.training_seconds += time.time() - start_time
        self.pass_number = self.pass_number + 1
        self.next_step_of_pass = 0

    def run(self):
        """Trains until the last pass."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model.train()
        while not self.is_finished():
            self._run_pass()
            self._save()
        print("\r  {}: {:,} steps, {:.1f} min{}".format(self.plan.name, self.step, self.training_seconds / 60,
                                                       " " * 30), flush=True)
