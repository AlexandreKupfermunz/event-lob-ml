"""What each version of the same-day test learns and measures, in order. No PyTorch here.

A slot = 30 minutes of a session. Slot 0 is 18:00-18:30, slot 31 is 09:30-10:00.
Example, version `today`, on Tuesday:
    learn slots 0 to 30 of Tuesday, measure slot 31, learn slot 31, measure slot 32...
Version `yesterday`: the same, but each learned slot comes from Monday.
The two versions learn the same number of blocks in each slot.

`nightly` and `continuous` share one training, on the whole week. The weights of the start of Wednesday have
learned all Monday and all Tuesday. Nightly = these weights, not changed during Wednesday. Continuous = they
also learn each slot of Wednesday. So the only difference between the two is the same day.
"""

import dataclasses
import datetime

from src.calendars.cme_sessions import build_session
from src.calendars.weeks import list_week_sessions
from src.continual.setting_choice import choose_setting, list_settings

FROZEN = "frozen"
TODAY = "today"
YESTERDAY = "yesterday"
NIGHTLY = "nightly"
CONTINUOUS = "continuous"
WEEK = "week"                        # the training shared by nightly and continuous
TUNED_VERSIONS = [TODAY, YESTERDAY]
NANOSECONDS_PER_MINUTE = 60 * 1_000_000_000
MINUTES_FROM_MIDNIGHT_TO_OPEN = 18 * 60


@dataclasses.dataclass(frozen=True)
class Learn:
    """Learn one slot of a day. paired_day: never more blocks than this other day has in the same slot."""

    day: str
    slot: int
    paired_day: str = None


@dataclasses.dataclass(frozen=True)
class Measure:
    """Measure every message of one slot. The result is counted for `version`."""

    version: str
    day: str
    slot: int


@dataclasses.dataclass(frozen=True)
class RunPlan:
    """One run: a list of actions, always from the pre-trained model. setting None = nothing is learned."""

    name: str
    setting: object
    actions: tuple


def find_slot(time_text, slot_minutes):
    """Number of the slot that starts at a New York time. "09:30" gives 31."""
    hours, minutes = time_text.split(":")
    minute_of_session = (int(hours) * 60 + int(minutes) - MINUTES_FROM_MIDNIGHT_TO_OPEN) % (24 * 60)
    if minute_of_session % slot_minutes != 0:
        raise ValueError("No slot starts at " + time_text)
    return minute_of_session // slot_minutes


def list_measured_slots(config):
    """Slots of the measure, in order."""
    return list(range(find_slot(config["measure_from"], config["slot_minutes"]),
                      find_slot(config["measure_until"], config["slot_minutes"])))


def count_slots(day, slot_minutes):
    """Slots of a session, from the open to the close."""
    session = build_session(datetime.date.fromisoformat(day))
    return (session.close_ns - session.open_ns) // (slot_minutes * NANOSECONDS_PER_MINUTE)


def slot_bounds(day, slot, slot_minutes):
    """Start and end of a slot, in UTC nanoseconds. The end is not in the slot."""
    open_ns = build_session(datetime.date.fromisoformat(day)).open_ns
    length = slot_minutes * NANOSECONDS_PER_MINUTE
    return open_ns + slot * length, open_ns + (slot + 1) * length


def list_measured_days(sunday_text):
    """[(day before, day)], Tuesday to Friday. Monday has no day before in the same week."""
    days = list_week_sessions(datetime.date.fromisoformat(sunday_text))
    return list(zip(days[:-1], days[1:]))


def plan_frozen_day(config, day):
    """The pre-trained model, never changed."""
    actions = [Measure(FROZEN, day, slot) for slot in list_measured_slots(config)]
    return RunPlan("{}_{}".format(FROZEN, day), None, tuple(actions))


def name_setting(setting):
    """Example: rate0.0003_passes2."""
    return "rate{}_passes{}".format(setting.learning_rate, setting.passes)


def plan_day(config, version, setting, day_before, day):
    """One day of `today` or `yesterday`. The day starts again from the pre-trained model."""
    if version == TODAY:
        learned_day, paired_day = day, day_before
    elif version == YESTERDAY:
        learned_day, paired_day = day_before, day
    else:
        raise ValueError("Unknown version: " + version)
    measured_slots = list_measured_slots(config)
    actions = []
    for slot in range(measured_slots[-1] + 1):
        if slot in measured_slots:
            actions.append(Measure(version, day, slot))
        if slot != measured_slots[-1]:                 # nothing is measured after the last one
            actions.append(Learn(learned_day, slot, paired_day))
    return RunPlan("{}_{}_{}".format(version, name_setting(setting), day), setting, tuple(actions))


def plan_week(config, setting, sunday_text):
    """The whole week without a new start. It gives the measures of `nightly` and `continuous`."""
    measured_slots = list_measured_slots(config)
    pairs = list_measured_days(sunday_text)
    monday = pairs[0][0]
    actions = [Learn(monday, slot) for slot in range(count_slots(monday, config["slot_minutes"]))]
    for _, day in pairs:
        actions += [Measure(NIGHTLY, day, slot) for slot in measured_slots]
        if day == pairs[-1][1]:
            slot_count = measured_slots[-1] + 1        # the end of Friday changes no measure
        else:
            slot_count = count_slots(day, config["slot_minutes"])
        for slot in range(slot_count):
            if slot in measured_slots:
                actions.append(Measure(CONTINUOUS, day, slot))
            if day != pairs[-1][1] or slot != measured_slots[-1]:
                actions.append(Learn(day, slot))
    return RunPlan("{}_{}_{}".format(WEEK, name_setting(setting), sunday_text), setting, tuple(actions))


def plan_settings_week(config):
    """Every try, on the week of the settings."""
    plans = []
    for version in TUNED_VERSIONS:
        for setting in list_settings(config):
            for day_before, day in list_measured_days(config["settings_week"]):
                plans.append(plan_day(config, version, setting, day_before, day))
    return plans


def plan_measure_week(config, chosen):
    """{version: its runs} on the week of the measure, with the chosen settings."""
    pairs = list_measured_days(config["measure_week"])
    plans = {FROZEN: [plan_frozen_day(config, day) for _, day in pairs]}
    for version in TUNED_VERSIONS:
        plans[version] = [plan_day(config, version, chosen[version], day_before, day) for day_before, day in pairs]
    # Nightly and continuous have no try of their own: they use the setting of `today`.
    plans[WEEK] = [plan_week(config, chosen[TODAY], config["measure_week"])]
    return plans


def choose_settings(config, read_bits):
    """{version: setting}. The lowest loss on the 4 days of the settings week, all the messages together.

    read_bits(list of runs, version) gives bits per message.
    """
    settings = list_settings(config)
    chosen = {}
    for version in TUNED_VERSIONS:
        losses = []
        for setting in settings:
            plans = [plan_day(config, version, setting, day_before, day)
                     for day_before, day in list_measured_days(config["settings_week"])]
            losses.append(read_bits(plans, version))
        chosen[version] = choose_setting(settings, losses, 0.0)
    return chosen
