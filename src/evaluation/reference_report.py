"""Report on the simple references of phase 8."""

from src.eda.day_windows import build_window_names
from src.eda.report_text import build_table, number_text
from src.evaluation.token_loss import EVERY_MESSAGE, FIRST_OF_EVENT
from src.training.stream_fields import MERGED

DECIMALS = 2
MARKET_FIELD = "market"


def list_message_fields(table):
    """The fields of the message, without the market."""
    return [name for name in table.field_names if name != MARKET_FIELD]


def list_markets(stream_name, market_names):
    """Markets of a stream."""
    if stream_name == MERGED:
        return market_names
    return [stream_name]


def build_total_table(results, days):
    """Total loss of every reference, on every day and every stream."""
    headers = ["Stream, market", "Reference"]
    for day in days:
        headers.append(day)
        headers.append(day + ", first of event")
    rows = []
    for stream_name, losses_by_day in results.items():
        for model_name, table in losses_by_day[days[0]].items():
            for market_name in list_markets(stream_name, table.market_names):
                row = [stream_name + ", " + market_name, model_name]
                for day in days:
                    day_table = losses_by_day[day][model_name]
                    for messages in [EVERY_MESSAGE, FIRST_OF_EVENT]:
                        total = day_table.total(list_message_fields(table), market_name=market_name,
                                                messages=messages)
                        row.append(number_text(total, DECIMALS))
                rows.append(row)
    return build_table(headers, rows)


def build_field_table(losses, market_name, messages):
    """Loss of each field, one column per reference."""
    first_table = next(iter(losses.values()))
    rows = []
    for place, field in enumerate(first_table.field_names):
        row = [field]
        for table in losses.values():
            row.append(number_text(table.field_means(market_name=market_name, messages=messages)[place], DECIMALS))
        rows.append(row)
    total_row = ["Sum, market excluded"]
    for table in losses.values():
        total = table.total(list_message_fields(table), market_name=market_name, messages=messages)
        total_row.append(number_text(total, DECIMALS))
    rows.append(total_row)
    return build_table(["Field"] + list(losses), rows)


def build_window_table(losses, market_name, window_names):
    """Total loss of each part of the day."""
    first_table = next(iter(losses.values()))
    headers = ["Part of the day", "Messages"]
    for name in losses:
        headers.append(name)
        headers.append(name + ", first of event")
    rows = []
    for window_name in window_names:
        count = first_table.message_count(market_name=market_name, window_name=window_name)
        row = [window_name, "{:,}".format(count)]
        for table in losses.values():
            for messages in [EVERY_MESSAGE, FIRST_OF_EVENT]:
                total = table.total(list_message_fields(table), market_name=market_name,
                                    window_name=window_name, messages=messages)
                row.append(number_text(total, DECIMALS))
        rows.append(row)
    return build_table(headers, rows)


def build_report(config, results):
    """Builds the report. results: {stream: {day: {reference: LossTable}}}."""
    validation = config["validation"]
    days = config["training"] + [validation]
    lines = [
        "# Phase 8: simple references for the next message", "",
        "Written by `scripts/measure_references.py`. Do not edit by hand.", "",
        "- Loss in bits per message: lower is better. One bit less = twice more probability on what happened.",
        "- Counted on " + ", ".join(config["training"]) + ". The validation day is " + validation
        + ". The test day of round 1 is not used.",
        "- `frequencies`: how often each value comes. `previous message`: reads only the message before.",
        "- `chained`: the fields are predicted one after the other, so the action helps to predict the rest.",
        "- The market is supposed to be known for the other fields. In " + MERGED + ", its own loss is apart.",
        "- `first of event`: only the first message of each event. The end of an event is easy to guess.",
        "- The losses of two streams are not comparable: the time field is not the same.",
        "- A good loss on the next message does not show that the price can be predicted.", "",
        "## Total loss, market excluded", "",
    ]
    lines += build_total_table(results, days)
    for stream_name, losses_by_day in results.items():
        losses = losses_by_day[validation]
        for market_name in list_markets(stream_name, next(iter(losses.values())).market_names):
            name = stream_name + ", " + market_name + " messages, " + validation
            lines += ["## " + name, "", "Every message.", ""]
            lines += build_field_table(losses, market_name, EVERY_MESSAGE)
            lines += ["First message of each event.", ""]
            lines += build_field_table(losses, market_name, FIRST_OF_EVENT)
            lines += ["Sum by part of the day, market excluded.", ""]
            lines += build_window_table(losses, market_name, build_window_names(config["windows"]))
    return "\n".join(lines).rstrip() + "\n"
