"""Report of the speed test."""

from src.eda.report_text import build_table, number_text

SECONDS_PER_MINUTE = 60


def minutes_text(message_count, speed):
    """Time to learn once from every message."""
    return number_text(message_count / speed / SECONDS_PER_MINUTE, 1)


def build_report(config, machine, problems, results, long_speeds, is_complete):
    """Builds the report. It is written again after every case, so a stop loses nothing."""
    pass_messages = config["messages_per_pass"]
    lines = [
        "# Phase 8: speed of the transformer", "",
        "Written by `scripts/measure_speed.py`. Do not edit by hand.", "",
        "- Machine: " + machine + ".",
        "- Stream: " + config["stream"] + ". Chained heads: " + str(config["chained_heads"]) + ".",
        "- Speed = messages predicted per second. `Learning`: loss, gradients and new weights. "
        "`Reading`: loss only.",
        "- One pass = {:,} messages, each one predicted once.".format(pass_messages),
        "- Random weights and a few steps: nothing here says how well a model predicts.", "",
    ]
    if not is_complete:
        lines += ["**The test is not finished.**", ""]
    if len(problems) == 0:
        lines += ["Check of the device: same loss as the CPU, and no message sees the future.", ""]
    else:
        lines += ["**Check of the device FAILED: " + "; ".join(problems) + ".**", ""]
    rows = []
    for result in results:
        rows.append([
            result.size_name, "{:.1f} M".format(result.parameter_count / 1e6), "{:,}".format(result.context_length),
            str(result.batch_size), result.precision, number_text(result.training_speed, 0),
            number_text(result.reading_speed, 0), number_text(result.memory_gb, 1),
            minutes_text(pass_messages, result.training_speed), result.problem])
    lines += build_table(["Model", "Parameters", "Context", "Sequences per step", "Precision", "Learning",
                          "Reading", "Memory (GB)", "Minutes per pass", "Problem"], rows)
    if len(long_speeds) > 0:
        long_case = config["long_case"]
        lines += ["## Without a break", "",
                  "Model `{}`, context {:,}, {}, {} seconds in {} parts. A lower speed at the end = the "
                  "machine is hot.".format(long_case["size"], long_case["context"], long_case["precision"],
                                           long_case["seconds"], long_case["parts"]), ""]
        rows = []
        for number, speed in enumerate(long_speeds, start=1):
            rows.append([str(number), number_text(speed, 0), minutes_text(pass_messages, speed)])
        lines += build_table(["Part", "Learning", "Minutes per pass"], rows)
    return "\n".join(lines).rstrip() + "\n"
