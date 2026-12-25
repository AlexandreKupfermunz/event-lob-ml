"""Remembers which stages of a week are complete, so that a stopped run goes on where it was.

One small file per stage: <interim_dir>/weeks/<Sunday>/<stage>.json. It is written when the stage is complete.
A second one, <stage>.started, says that the files of the stage are ours, even after a stop in the middle.
A stage is done again if its settings, one of its inputs or one of its output files changed.
"""

import json
import time


class StageMarker:
    """The marker of one stage of one week."""

    def __init__(self, folder, name):
        self.path = folder / (name + ".json")
        self.start_path = folder / (name + ".started")

    def read(self):
        """Content of the marker. None if the stage was never complete."""
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text(encoding="utf-8"))

    def is_done(self, settings, inputs, outputs):
        """True if the stage is complete, with the same settings and inputs, and its files are still there."""
        saved = self.read()
        if saved is None:
            return False
        is_same_work = saved["settings"] == to_json(settings) and saved["inputs"] == to_json(inputs)
        return is_same_work and saved["outputs"] == describe_files(outputs)

    def start(self):
        """The stage starts to write its files."""
        self.start_path.parent.mkdir(parents=True, exist_ok=True)
        self.start_path.touch()

    def was_started(self):
        """True if this pipeline has already written files for this stage."""
        return self.start_path.exists()

    def write(self, settings, inputs, outputs):
        """The stage is complete."""
        content = {"settings": to_json(settings), "inputs": to_json(inputs), "outputs": describe_files(outputs),
                   "finished_at": time.time_ns()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(".partial")
        temporary_path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
        temporary_path.replace(self.path)

    def finished_at(self):
        """When the stage was completed: this is the input of the next stage."""
        return self.read()["finished_at"]


def to_json(content):
    """The same content, as it is after a trip through a JSON file."""
    return json.loads(json.dumps(content))


def describe_files(paths):
    """Size of each file. None = missing."""
    description = {}
    for path in paths:
        if path.exists():
            description[path.name + " in " + path.parent.name] = path.stat().st_size
        else:
            description[path.name + " in " + path.parent.name] = None
    return description
