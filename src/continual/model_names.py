"""Names of the models of phase 10. The training and the report use the same names."""

from src.continual.setting_choice import choose_setting, list_settings
from src.continual.update_blocks import CONTROL, NAIVE, REPLAY, RETRAINED

FROZEN = "frozen"
UPDATE_METHODS = [NAIVE, REPLAY, CONTROL]
TUNED_METHODS = [NAIVE, REPLAY]


def name_update(step_name, method, setting, seed):
    """Example: step1_naive_rate0.0003_passes2_seed1."""
    return "{}_{}_rate{}_passes{}_seed{}".format(step_name, method, setting.learning_rate, setting.passes, seed)


def name_retrained(step_config):
    """The full retraining: a model of phase 8 at step 1, a new one at step 2."""
    if "retrained" in step_config:
        return step_config["retrained"]["name"]
    return step_config["name"] + "_" + RETRAINED


def choose_settings(config, read_loss):
    """{method: setting}, with the losses of the first step only. read_loss(model name, day) gives bits."""
    step_config = config["steps"][0]
    settings = list_settings(config["update"])
    chosen = {}
    for method in TUNED_METHODS:
        losses = [read_loss(name_update(step_config["name"], method, setting, step_config["seeds"][0]),
                            step_config["measure_day"]) for setting in settings]
        chosen[method] = choose_setting(settings, losses, config["update"]["equal_bits"])
    chosen[CONTROL] = chosen[NAIVE]
    return chosen


def list_step_models(step_config, chosen):
    """{method: names of its models, one per seed}."""
    models = {FROZEN: [step_config["start"]["name"]]}
    for method in UPDATE_METHODS:
        models[method] = [name_update(step_config["name"], method, chosen[method], seed)
                          for seed in step_config["seeds"]]
    models[RETRAINED] = [name_retrained(step_config)]
    return models


def list_all_days(step_config):
    """Old days, update day, measure day."""
    return step_config["old_days"] + [step_config["update_day"], step_config["measure_day"]]
