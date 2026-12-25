"""Runs the normalization of one raw file: tick size, start of the week, conversion."""

import yaml

from src.normalization import databento_mbo, week_start


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_expected_tick_size(product, root):
    """Reads the tick size of a product in configs/universe.yaml."""
    universe = load_yaml(root / "configs" / "universe.yaml")
    for target in universe["targets"]:
        if target["symbol"] == product:
            return target["tick_size"]
    raise ValueError("Product not in configs/universe.yaml: " + product)


def read_checked_tick_size(config, root):
    """Reads the tick size in the definition file and compares it with our config."""
    tick_size, instrument_id = databento_mbo.read_definition(root / config["definition_path"])
    expected = find_expected_tick_size(config["product"], root)
    if tick_size != expected:
        raise ValueError("Tick size: " + str(tick_size) + " in the data, " + str(expected) + " in the config")
    print("Instrument", instrument_id, "tick size", tick_size)
    return tick_size


def find_week_start(config, root):
    """Number of messages to skip at the start of the file. 0 for a week with a good Sunday."""
    problems = load_yaml(root / "configs" / "known_data_problems.yaml")
    blocks = databento_mbo.read_mbo_blocks(root / config["mbo_path"], config["chunk_rows"])
    skipped_rows = week_start.find_first_row(blocks, problems["broken_sunday_snapshots_since"])
    if skipped_rows > 0:
        print("Broken Sunday:", "{:,}".format(skipped_rows), "messages before Monday 00:00 UTC are ignored")
    return skipped_rows


def normalize_file(config, root):
    """Converts one raw file. Returns (one SessionQuality per session, number of rows skipped at the start)."""
    tick_size = read_checked_tick_size(config, root)
    skipped_rows = find_week_start(config, root)
    blocks = databento_mbo.read_mbo_blocks(root / config["mbo_path"], config["chunk_rows"])
    qualities = databento_mbo.normalize_blocks(
        week_start.skip_rows(blocks, skipped_rows), root / config["output_dir"], tick_size, config["venue"],
        config["symbol"], config["quality"], skipped_rows,
    )
    return qualities, skipped_rows
