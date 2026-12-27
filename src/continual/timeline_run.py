"""One run of the same-day test: a model that learns and is measured, in the order of its plan.

`last.pt`              everything needed to go on after a stop. Removed at the end.
`<measures>/<run>.json` the measures, once the run is complete.
The run stops with an error if a message to measure was already learned.
"""

import dataclasses
import json
import pathlib
import time

import numpy as np
import torch

from src.continual.same_day_plan import Learn
from src.continual.slot_blocks import count_whole_blocks, draw_slot_blocks, find_slot_places, seed_of_day
from src.continual.slot_measure import measure_slot
from src.continual.update_run import fingerprint
from src.training.device import wait_for_device
from src.training.message_validation import NATS_TO_BITS
from src.training.optimizer import build_optimizer, find_learning_rate
from src.training.pretraining_run import LAST_FILE, build_model, learn_from_blocks, load_file, save_file

RUN_SETTINGS = ["stream", "context", "chained_heads", "slot_minutes", "sequences_per_step", "precision",
                "weight_decay", "largest_gradient", "warm_up_steps", "seed", "block_minutes", "measure_from",
                "measure_until"]
STEPS_BETWEEN_READS = 100


def measure_path(folder, plan):
    """File of the measures of a run."""
    return pathlib.Path(folder) / (plan.name + ".json")


def describe_run(config, plan, project_root):
    """Everything that defines the run. A file of another run is refused."""
    description = {name: config[name] for name in RUN_SETTINGS}
    description["name"] = plan.name
    description["setting"] = None
    if plan.setting is not None:
        description["setting"] = dataclasses.asdict(plan.setting)
    description["action_count"] = len(plan.actions)
    description["vocabulary_sha256"] = fingerprint(project_root / config["vocabulary_path"])
    description["start_sha256"] = fingerprint(project_root / config["start_path"])
    return description


class TimelineRun:
    """The run of one plan."""

    def __init__(self, config, plan, open_day, project_root, device):
        """open_day(day) gives the MessageSession of a day, only when it is needed."""
        self.config = config
        self.plan = plan
        self.open_day = open_day
        self.device = device
        self.folder = project_root / config["checkpoint_dir"] / plan.name
        self.measure_path = measure_path(project_root / config["measures_dir"], plan)
        self.description = describe_run(config, plan, project_root)
        start = load_file(project_root / config["start_path"])
        self.vocabulary = open_day(plan.actions[0].day).vocabulary
        self.model = build_model(config, start["description"]["size"], self.vocabulary)
        self.model.load_state_dict(start["model"])
        self.model.to(device)
        self.optimizer = None
        if plan.setting is not None:
            self.settings = dict(config, learning_rate=plan.setting.learning_rate, last_learning_rate_share=1.0)
            self.optimizer = build_optimizer(self.model, plan.setting.learning_rate, config["weight_decay"])
        self.next_action = 0
        self.step = 0
        self.block_count = 0
        self.learning_seconds = 0.0
        self.records = []
        self.learned_ends = {}               # day -> first place that is not learned yet

    def restore(self):
        """Goes on from the last save. Returns False if there is none."""
        path = self.folder / LAST_FILE
        if not path.exists():
            return False
        saved = load_file(path)
        if saved["description"] != self.description:
            raise ValueError("This folder has a run with other settings: " + str(self.folder))
        self.model.load_state_dict(saved["model"])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(saved["optimizer"])
        for name in ["next_action", "step", "block_count", "learning_seconds", "records", "learned_ends"]:
            setattr(self, name, saved[name])
        return True

    def _save(self):
        """Saves everything needed to go on."""
        content = {"description": self.description, "model": self.model.state_dict()}
        if self.optimizer is not None:
            content["optimizer"] = self.optimizer.state_dict()
        for name in ["next_action", "step", "block_count", "learning_seconds", "records", "learned_ends"]:
            content[name] = getattr(self, name)
        self.folder.mkdir(parents=True, exist_ok=True)
        save_file(content, self.folder / LAST_FILE)

    def _find_places(self, day, slot):
        """Places of the messages of a slot."""
        return find_slot_places(self.open_day(day), day, slot, self.config["slot_minutes"])

    def _count_blocks(self, action):
        """Blocks to learn at each pass: the smaller number of the two days, if there are two."""
        first_place, end_place = self._find_places(action.day, action.slot)
        block_count = count_whole_blocks(end_place - first_place, self.config["context"])
        if action.paired_day is not None:
            first_place, end_place = self._find_places(action.paired_day, action.slot)
            block_count = min(block_count, count_whole_blocks(end_place - first_place, self.config["context"]))
        return block_count

    def _read_losses(self, waiting_losses):
        """Reading stops the GPU, so it is not done at each step."""
        if len(waiting_losses) == 0:
            return
        loss = float(torch.stack(waiting_losses).cpu().double().mean()) * NATS_TO_BITS
        if not np.isfinite(loss):
            raise RuntimeError("The loss is not a number any more. The last save is still good.")

    def _learn(self, action):
        """Learns one slot."""
        start_time = time.time()
        session = self.open_day(action.day)
        first_place, end_place = self._find_places(action.day, action.slot)
        block_count = self._count_blocks(action)
        batch_size = self.config["sequences_per_step"]
        waiting_losses = []
        for pass_number in range(self.plan.setting.passes):
            starts = draw_slot_blocks(first_place, end_place, self.config["context"], block_count,
                                      [self.config["seed"], seed_of_day(action.day), action.slot, pass_number])
            # The blocks of a last batch that is not full are left out.
            for first in range(0, block_count - batch_size + 1, batch_size):
                learning_rate = find_learning_rate(self.settings, self.step, 0.0)
                blocks = [(0, start) for start in starts[first:first + batch_size]]
                waiting_losses.append(learn_from_blocks(self.model, self.optimizer, [session], blocks, self.settings,
                                                        learning_rate, self.device))
                self.step = self.step + 1
                self.block_count = self.block_count + batch_size
                if len(waiting_losses) == STEPS_BETWEEN_READS:
                    self._read_losses(waiting_losses)
                    waiting_losses = []
        self._read_losses(waiting_losses)
        wait_for_device(self.device)
        self.learned_ends[action.day] = end_place
        self.learning_seconds += time.time() - start_time

    def _measure(self, action):
        """Measures one slot."""
        places = self._find_places(action.day, action.slot)
        if places[0] < self.learned_ends.get(action.day, 0):
            raise RuntimeError("A message to measure was already learned: " + str(action))
        self.records.append(measure_slot(self.model, self.open_day(action.day), places, action, self.config,
                                         self.vocabulary, self.device))

    def _write_measures(self):
        """The final file. The name is temporary until the file is complete."""
        content = {"description": self.description, "steps": self.step, "blocks": self.block_count,
                   "learning_seconds": self.learning_seconds, "records": self.records}
        self.measure_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = pathlib.Path(str(self.measure_path) + ".partial")
        temporary_path.write_text(json.dumps(content) + "\n", encoding="utf-8")
        temporary_path.replace(self.measure_path)

    def run(self):
        """Does all the actions that are left."""
        self.model.train()
        last_save = time.time()
        while self.next_action < len(self.plan.actions):
            action = self.plan.actions[self.next_action]
            if isinstance(action, Learn):
                self._learn(action)
            else:
                self._measure(action)
            self.next_action = self.next_action + 1
            print("\r  {}  {} of {}   ".format(self.plan.name, self.next_action, len(self.plan.actions)), end="",
                  flush=True)
            if time.time() - last_save >= self.config["seconds_between_saves"]:
                self._save()
                last_save = time.time()
        self._write_measures()
        (self.folder / LAST_FILE).unlink(missing_ok=True)
