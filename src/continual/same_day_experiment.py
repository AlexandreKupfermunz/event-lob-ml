"""The whole same-day test, in a fixed order. What is already done is not done again.

1. Week of the settings: every setting of `today` and `yesterday`, and the frozen model.
2. Choice of the settings, with the rule of the journal.
3. Week of the measure, with these settings. Its days are opened only now.
"""

import json

from src.continual.same_day_measures import SameDayMeasures
from src.continual.same_day_plan import (choose_settings, list_measured_days, plan_frozen_day, plan_measure_week,
                                         plan_settings_week)
from src.continual.timeline_run import TimelineRun, describe_run
from src.training.pretraining_run import MessageSession


class SameDayExperiment:
    """Runs all the plans of the config."""

    def __init__(self, config, project_root, device):
        self.config = config
        self.project_root = project_root
        self.device = device
        self.measures = SameDayMeasures(project_root / config["measures_dir"])
        self.sessions = {}

    def open_day(self, day):
        """Opens a day the first time it is needed."""
        if day not in self.sessions:
            self.sessions[day] = MessageSession(self.config, day, self.project_root)
        return self.sessions[day]

    def _check_description(self, plan):
        """A file made with other settings is refused."""
        # Through JSON, so that it is equal to the one read in the file.
        description = json.loads(json.dumps(describe_run(self.config, plan, self.project_root)))
        if self.measures.read(plan)["description"] != description:
            raise ValueError("A run was made with other settings: " + plan.name)

    def run_plan(self, plan):
        """Does a run if it is not complete."""
        if self.measures.is_missing(plan):
            run = TimelineRun(self.config, plan, self.open_day, self.project_root, self.device)
            if run.restore():
                print("  {}: going on from action {}".format(plan.name, run.next_action), flush=True)
            run.run()
        self._check_description(plan)
        content = self.measures.read(plan)
        versions = sorted({record["version"] for record in content["records"]})
        text = ", ".join("{} {:.4f} bits".format(version, self.measures.bits([plan], version))
                         for version in versions)
        print("\r  {}: {}, {:,} steps, {:.1f} min of learning{}".format(
            plan.name, text, content["steps"], content["learning_seconds"] / 60, " " * 20), flush=True)

    def run(self):
        """The whole test."""
        print("Week of the settings: " + self.config["settings_week"], flush=True)
        for _, day in list_measured_days(self.config["settings_week"]):
            self.run_plan(plan_frozen_day(self.config, day))
        for plan in plan_settings_week(self.config):
            self.run_plan(plan)
        chosen = choose_settings(self.config, self.measures.bits)
        for version, setting in chosen.items():
            print("  Kept for {}: learning rate {}, passes {}".format(version, setting.learning_rate, setting.passes),
                  flush=True)
        print("Week of the measure: " + self.config["measure_week"], flush=True)
        for plans in plan_measure_week(self.config, chosen).values():
            for plan in plans:
                self.run_plan(plan)
