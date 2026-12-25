"""Report of the long trainings: loss of each validation day, and choice of the number of passes."""

import numpy as np

from src.eda.report_text import build_table, number_text
from src.evaluation.pretraining_report import build_history_table
from src.evaluation.token_loss import FIRST_OF_EVENT


def mean_loss(tables):
    """Mean of the days, in bits per message. Each day has the same weight."""
    return float(np.mean([table.total() for table in tables.values()]))


def choose_passes(config, short_loss, long_loss):
    """Rule of the journal. Returns (kept number of passes, one sentence)."""
    choice = config["passes_choice"]
    gain = short_loss - long_loss
    if gain >= choice["smallest_gain_bits"]:
        kept = choice["long_passes"]
    else:
        kept = choice["short_passes"]
    text = "{} passes win {:.3f} bit against {}, and {} are needed. **Number of passes kept: {}.**".format(
        choice["long_passes"], gain, choice["short_passes"], choice["smallest_gain_bits"], kept)
    return kept, text


def build_day_table(results):
    """One line per day, one column per model."""
    names = list(results)
    days = list(results[names[0]]["tables"])
    rows = []
    for day in days:
        rows.append([day] + [number_text(results[name]["tables"][day].total(), 3) for name in names]
                    + [number_text(results[name]["tables"][day].total(messages=FIRST_OF_EVENT), 3) for name in names])
    rows.append(["Mean of the days"] + [number_text(mean_loss(results[name]["tables"]), 3) for name in names]
                + [number_text(np.mean([table.total(messages=FIRST_OF_EVENT)
                                        for table in results[name]["tables"].values()]), 3) for name in names])
    return build_table(["Day"] + names + [name + ", first of event" for name in names], rows)


def build_report(config, results):
    """results: name -> {tables, history, is_finished, step, passes}. Only complete measures are used."""
    lines = [
        "# Pre-training on several weeks", "",
        "Written by `scripts/report_week_pretraining.py`. Do not edit by hand.", "",
        "- Stream: " + config["stream"] + ". Training: " + str(len(config["training"])) + " sessions. Validation: "
        + str(len(config["validation_days"])) + " days. The final test is not read.",
        "- Bits per message, every message of each day: lower is better.",
        "- The validation days choose the kept model and the number of passes, so their loss is a little too good.",
        "- A good loss on the next message does not show that the price can be predicted.", "",
        "## Number of passes", "",
    ]
    by_passes = {result["passes"]: result for result in results.values()}
    choice = config["passes_choice"]
    if choice["short_passes"] in by_passes and choice["long_passes"] in by_passes:
        lines += [choose_passes(config, mean_loss(by_passes[choice["short_passes"]]["tables"]),
                                mean_loss(by_passes[choice["long_passes"]]["tables"]))[1], ""]
    else:
        lines += ["The two trainings are not finished: no choice yet.", ""]
    lines += ["## Loss of each day", ""] + build_day_table(results)
    for name, result in results.items():
        lines += ["## Training of `" + name + "`", "", "`Validation` = the fixed sample of blocks. Kept model: step {:,}."
                  .format(result["step"]), ""]
        lines += build_history_table(result["history"])
    return "\n".join(lines).rstrip() + "\n"
