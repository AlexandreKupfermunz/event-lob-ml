"""The whole experiment, in a fixed order. What is already done is not done again.

1. First step: every setting of naive and replay, measured on the measure day only.
2. Choice of the settings, with the rule of the journal.
3. First step: control, and every measure of the chosen models.
4. Second step, with the same settings. Its measure day is opened only now.
"""

import json

from src.continual.block_validation import BlockValidationDay
from src.continual.day_measure import measure_path, read_measure, write_measure, write_run
from src.continual.model_names import (TUNED_METHODS, UPDATE_METHODS, choose_settings, list_all_days,
                                       list_step_models, name_retrained, name_update)
from src.continual.setting_choice import list_settings
from src.continual.update_blocks import RETRAINED
from src.continual.update_run import FINAL_FILE, UpdatePlan, UpdateRun, describe_plan
from src.training.pretraining_run import BEST_FILE, LAST_FILE, MessageSession, build_model, load_file


class Experiment:
    """Trains and measures the models of the config."""

    def __init__(self, config, project_root, device):
        self.config = config
        self.project_root = project_root
        self.device = device
        self.measures_dir = project_root / config["measures_dir"]
        self.sessions = {}
        self.days = {}

    def _open_session(self, day):
        """Opens a day the first time it is needed."""
        if day not in self.sessions:
            self.sessions[day] = MessageSession(self.config, day, self.project_root)
        return self.sessions[day]

    def _measure_day(self, model, model_name, day, description):
        """Measures a model on one day."""
        if day not in self.days:
            self.days[day] = BlockValidationDay(self.config, self._open_session(day), day)
        measure = self.days[day].measure_day(model, self.device, self.config["precision"])
        write_measure(self.measures_dir, model_name, day, measure, description)
        print("    {} on {}: {:.4f} bits".format(model_name, day, measure.table.total()), flush=True)

    def _find_missing_days(self, model_name, days, description):
        """Days without a measure. A measure of another model with the same name is refused."""
        missing = []
        for day in days:
            if not measure_path(self.measures_dir, model_name, day).exists():
                missing.append(day)
            elif read_measure(self.measures_dir, model_name, day)[1] != description:
                raise ValueError("A measure was made with other settings: " + model_name + " " + day)
        return missing

    def _measure_model(self, model_name, size, weights_path, description, days):
        """Measures the days that are missing."""
        # Through JSON, so that it is equal to the one read in the files.
        description = json.loads(json.dumps(description))
        missing = self._find_missing_days(model_name, days, description)
        if len(missing) == 0:
            return
        settings = dict(self.config)
        settings["seed"] = 0                      # the first weights are replaced just below
        model = build_model(settings, size, self._open_session(missing[0]).vocabulary)
        model.load_state_dict(load_file(weights_path)["model"])
        model.to(self.device)
        for day in missing:
            self._measure_day(model, model_name, day, description)

    def measure_saved_model(self, model_config, days):
        """Measures a model of phase 8."""
        folder = self.project_root / model_config["folder"]
        best = load_file(folder / BEST_FILE)
        self._measure_model(model_config["name"], best["description"]["size"], folder / BEST_FILE,
                            {"phase8": best["description"], "step": best["step"]}, days)
        seconds = None
        if (folder / LAST_FILE).exists():
            seconds = sum(measure["training_seconds"] for measure in load_file(folder / LAST_FILE)["history"])
        write_run(self.measures_dir, model_config["name"], {"steps": best["step"], "training_seconds": seconds})

    def train_and_measure(self, plan, days):
        """Trains a model if it is not done, then measures the days that are missing."""
        final_path = self.project_root / self.config["checkpoint_dir"] / plan.name / FINAL_FILE
        description = describe_plan(self.config, plan, self.project_root)
        if not final_path.exists():
            run = UpdateRun(self.config, plan, [self._open_session(day) for day in plan.days],
                            self.project_root, self.device)
            if run.restore():
                print("  {}: going on from step {:,}".format(plan.name, run.step), flush=True)
            run.run()
        final = load_file(final_path)
        if final["description"] != description:
            raise ValueError("This folder has a training with other settings: " + str(final_path.parent))
        write_run(self.measures_dir, plan.name, {"steps": final["step"],
                                                 "training_seconds": final["training_seconds"],
                                                 "history": final["history"]})
        self._measure_model(plan.name, plan.size, final_path, description, days)

    def _plan_update(self, step_config, method, setting, seed):
        """An update of the start model of a step."""
        start_path = step_config["start"]["folder"] + "/" + BEST_FILE
        size = load_file(self.project_root / start_path)["description"]["size"]
        return UpdatePlan(name_update(step_config["name"], method, setting, seed), method,
                          step_config["old_days"] + [step_config["update_day"]], setting.learning_rate,
                          setting.passes, self.config["update"]["warm_up_steps"], seed, size, start_path)

    def _plan_retraining(self, step_config):
        """The full retraining of a step."""
        retraining = self.config["retraining"]
        return UpdatePlan(name_retrained(step_config), RETRAINED,
                          step_config["old_days"] + [step_config["update_day"]], retraining["learning_rate"],
                          retraining["passes"], retraining["warm_up_steps"], retraining["seed"],
                          retraining["size"], None)

    def _read_loss(self, model_name, day):
        """Bits per message, every message."""
        return read_measure(self.measures_dir, model_name, day)[0].table.total()

    def try_settings(self):
        """Every setting of naive and replay at the first step. Returns the chosen settings."""
        step_config = self.config["steps"][0]
        for method in TUNED_METHODS:
            for setting in list_settings(self.config["update"]):
                plan = self._plan_update(step_config, method, setting, step_config["seeds"][0])
                self.train_and_measure(plan, [step_config["measure_day"]])
        return choose_settings(self.config, self._read_loss)

    def run_step(self, step_config, chosen):
        """Every model of one step, on all its days."""
        days = list_all_days(step_config)
        self.measure_saved_model(step_config["start"], days)
        for seed in step_config["seeds"]:
            for method in UPDATE_METHODS:
                self.train_and_measure(self._plan_update(step_config, method, chosen[method], seed), days)
        if "retrained" in step_config:
            self.measure_saved_model(step_config["retrained"], days)
        else:
            self.train_and_measure(self._plan_retraining(step_config), days)

    def run(self):
        """The whole experiment."""
        print("Settings of the updates", flush=True)
        chosen = self.try_settings()
        for method, setting in chosen.items():
            print("  {}: learning rate {}, passes {}".format(method, setting.learning_rate, setting.passes))
        for step_config in self.config["steps"]:
            print("Models of " + step_config["name"], flush=True)
            for method, names in list_step_models(step_config, chosen).items():
                print("  {}: {}".format(method, ", ".join(names)), flush=True)
            self.run_step(step_config, chosen)
