"""Which weeks of the plan are used, and are their files here?"""

from src.calendars.weeks import find_week
from src.pipeline.week_paths import WeekPaths

TRAINING = "training"
VALIDATION = "validation"
DRAFT_ENDING = "_draft"


def list_paths(weeks_config, pipeline_config, root, role):
    """The paths of every week of the plan with this role."""
    paths = []
    for week_config in weeks_config["weeks"]:
        if week_config["role"] == role:
            paths.append(WeekPaths(root, pipeline_config, find_week(weeks_config, week_config["sunday"])))
    return paths


def is_merged(paths):
    """True if the merged files of the week are here. A part of a week is a mistake."""
    files = paths.session_files(paths.merged_folder())
    found = [path for path in files if path.exists()]
    if 0 < len(found) < len(files):
        raise FileNotFoundError("The week of " + paths.week.name + " is not complete: "
                                + str(len(found)) + " merged files of " + str(len(files)))
    return len(found) == len(files)


def choose_weeks(all_paths, is_draft):
    """The real version needs all the training weeks. A draft uses the weeks that are here."""
    ready = []
    missing = []
    for paths in all_paths:
        if is_merged(paths):
            ready.append(paths)
        else:
            missing.append(paths.week.name)
    if len(missing) > 0 and not is_draft:
        raise FileNotFoundError("Training weeks not ready: " + ", ".join(missing) + ". Use --draft for a test.")
    if len(ready) == 0:
        raise FileNotFoundError("No training week is ready")
    return ready
