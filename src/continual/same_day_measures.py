"""Reads the measures of the same-day test. No PyTorch here, so the report can use it."""

import json

import numpy as np

EVERY_COLUMN = [0, 1]
FIRST_COLUMN = [1]


class SameDayMeasures:
    """Reads each file once."""

    def __init__(self, folder):
        self.folder = folder
        self.saved = {}

    def path(self, plan):
        """File of a run."""
        return self.folder / (plan.name + ".json")

    def is_missing(self, plan):
        """True if the run is not complete."""
        return not self.path(plan).exists()

    def read(self, plan):
        """The content of the file of a run."""
        if plan.name not in self.saved:
            self.saved[plan.name] = json.loads(self.path(plan).read_text(encoding="utf-8"))
        return self.saved[plan.name]

    def list_records(self, plans, version, day=None, slots=None):
        """Records of one version, in the order of the time. None = every day, or every slot."""
        records = []
        for plan in plans:
            for record in self.read(plan)["records"]:
                is_chosen = record["version"] == version
                if day is not None and record["day"] != day:
                    is_chosen = False
                if slots is not None and record["slot"] not in slots:
                    is_chosen = False
                if is_chosen:
                    records.append(record)
        return sorted(records, key=lambda record: (record["day"], record["slot"]))

    def add_blocks(self, plans, version, columns=EVERY_COLUMN, day=None, slots=None):
        """Sums of bits, numbers of messages and numbers of the blocks of 15 minutes."""
        records = self.list_records(plans, version, day, slots)
        sums = np.concatenate([np.array(record["sums"])[:, columns].sum(axis=1) for record in records])
        counts = np.concatenate([np.array(record["counts"])[:, columns].sum(axis=1) for record in records])
        numbers = np.concatenate([record["block_numbers"] for record in records])
        return sums, counts, numbers

    def bits(self, plans, version, columns=EVERY_COLUMN, day=None, slots=None):
        """Bits per message."""
        sums, counts, _ = self.add_blocks(plans, version, columns, day, slots)
        return float(sums.sum() / counts.sum())
