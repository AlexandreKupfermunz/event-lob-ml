"""Report of the fine-tuning (phase 9): is the transformer better than the hand-made features?"""

import numpy as np

from src.eda.report_text import build_table, number_text
from src.evaluation.baseline_report import build_trade_lines
from src.evaluation.probabilities import naive_probabilities
from src.evaluation.probing_report import build_comparison_lines, build_losses, build_skill_lines
from src.models.decision_inputs import to_classes
from src.training.baseline_run import RoundResult, load_round_rows, load_training_rows, read_predictions


def read_saved(path, test_times):
    """Probabilities of a model of phase 9, for exactly these test decisions."""
    saved = np.load(path)
    if not np.array_equal(saved["test_times"], test_times):
        raise ValueError("The model does not have the same decisions: " + str(path))
    return saved


def find_prediction_path(config, model_config, round_name, horizon, root):
    """File of one model. Example: finetuned_round1_10s.npz."""
    file_name = model_config["file"].format(round=round_name, horizon=horizon)
    return root / model_config["folder"] / file_name


def list_finished_models(config, root):
    """A model is in the report only if its two rounds and its two horizons are finished."""
    finished = []
    for model_config in config["models"]:
        paths = [find_prediction_path(config, model_config, round_config["name"], test["horizon_seconds"], root)
                 for round_config in config["rounds"] for test in config["tests"]]
        if all(path.exists() for path in paths):
            finished.append(model_config)
    return finished


def load_round_result(config, round_config, horizon, models, root):
    """Labels, naive model, models of phase 6 and models of phase 9, for one round and one horizon."""
    training = [load_training_rows(config, round_config, name, horizon, root) for name in round_config["training"]]
    validation = load_round_rows(config, round_config, round_config["validation"], horizon, root)
    test = load_round_rows(config, round_config, round_config["test"], horizon, root)
    training_classes = np.concatenate([to_classes(rows.outcomes["label"]) for rows in training])
    result = RoundResult(validation, test, naive_probabilities(training_classes, len(test.times_ns)),
                         {}, {}, {}, {}, {})
    for saved_config in config["saved_models"]:
        version = saved_config["version"]
        result.test_probabilities[saved_config["name"]] = read_predictions(
            root / saved_config["predictions_dir"], round_config["name"], horizon, test.times_ns, [version])[version]
    for model_config in models:
        path = find_prediction_path(config, model_config, round_config["name"], horizon, root)
        saved = read_saved(path, test.times_ns)
        if len(saved["validation"]) != len(validation.times_ns):
            raise ValueError("Not the same validation decisions: " + str(path))
        result.validation_probabilities[model_config["name"]] = saved["validation"]
        result.test_probabilities[model_config["name"]] = saved["test"]
        if "step" in saved:
            result.choices[model_config["name"]] = int(saved["step"])
    return result


def build_step_lines(results):
    """Training step of the kept weights."""
    rows = []
    for (round_name, horizon), result in results.items():
        for name, step in result.choices.items():
            rows.append(["Round " + round_name + ", " + str(horizon) + " s, " + name, number_text(step, 0)])
    return ["## Step of the kept weights", "", "Chosen on the validation day.", ""] + build_table(["", "Step"], rows)


def build_finetuning_report(config, results, models):
    """The whole report, in Markdown."""
    model_names = [model["name"] for model in models]
    names = [model["name"] for model in config["saved_models"]] + model_names
    lines = [
        "# Phase 9: fine-tuning of the transformer, " + config["market"], "",
        "Written by `scripts/report_finetuning.py`. Do not edit by hand. The rules and the conclusions are in "
        "`reports/JOURNAL.md`.", "",
        "- P0, V1, V3: logistic regressions of phase 6. P1: frozen transformer (probing).",
        "- Fine-tuned: all the weights learn the barriers. Control: the same training from random weights.",
        "- Test days: " + ", ".join(round_config["test"] for round_config in config["rounds"])
        + ". They have been read several times: a success must be confirmed on new weeks.",
        "- Intervals: 95%, blocks of " + str(config["block_seconds"] // 60) + " minutes.", "",
    ]
    for model in config["models"]:
        if model["name"] not in model_names:
            lines += ["**Not finished yet: " + model["name"] + ".**", ""]
    secondary = [pair for pair in config["secondary_comparisons"] if pair[0] in names and pair[1] in names]
    for test_config in config["tests"]:
        losses = build_losses(config, test_config, results, names)
        lines += ["## " + test_config["name"] + ": " + str(test_config["horizon_seconds"]) + " s, "
                  + "-".join(test_config["window"]) + ", " + str(len(np.unique(losses.blocks))) + " blocks", ""]
        lines += build_skill_lines(config, losses)
        lines += ["### Comparison that decides", ""]
        lines += build_comparison_lines(config, losses, config["deciding_comparisons"])
        lines += ["### Secondary questions", ""] + build_comparison_lines(config, losses, secondary)
        lines += ["### Trades", "", "The two test days, one position at a time. Means in ticks. No latency.", ""]
        lines += build_trade_lines(config, test_config, results, model_names)
    return "\n".join(lines + build_step_lines(results)).rstrip() + "\n"
