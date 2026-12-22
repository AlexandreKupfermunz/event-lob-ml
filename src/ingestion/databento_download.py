"""Databento download: estimate first, then download, and write everything in the MANIFEST.

Project rule: never download without having seen the estimated cost.
"""

import csv
import datetime
import hashlib
import pathlib

MANIFEST_COLUMNS = [
    "source", "dataset", "schema", "symbols", "start", "end",
    "path", "bytes_on_disk", "sha256", "estimated_cost_usd", "downloaded_at_utc",
]


def build_raw_path(raw_root, dataset, schema, symbols, start, end):
    """Builds the raw file path, for example
    data/raw/databento/GLBX.MDP3/mbo/NQH5/20250202T2300_20250207T2200.dbn.zst
    """
    symbol_part = "-".join(symbols)
    start_part = start.replace("-", "").replace(":", "").replace("Z", "")[:13]
    end_part = end.replace("-", "").replace(":", "").replace("Z", "")[:13]
    file_name = start_part + "_" + end_part + ".dbn.zst"
    return pathlib.Path(raw_root) / "databento" / dataset / schema / symbol_part / file_name


def estimate_request(client, dataset, schema, symbols, stype_in, start, end):
    """Asks Databento for the cost, the billable size and the number of messages.

    These calls are free. Returns a dictionary.
    """
    cost_usd = client.metadata.get_cost(
        dataset=dataset, schema=schema, symbols=symbols,
        stype_in=stype_in, start=start, end=end,
    )
    billable_bytes = client.metadata.get_billable_size(
        dataset=dataset, schema=schema, symbols=symbols,
        stype_in=stype_in, start=start, end=end,
    )
    record_count = client.metadata.get_record_count(
        dataset=dataset, schema=schema, symbols=symbols,
        stype_in=stype_in, start=start, end=end,
    )
    estimate = {
        "schema": schema,
        "cost_usd": float(cost_usd),
        "billable_gb": billable_bytes / 1e9,
        "record_count": int(record_count),
    }
    return estimate


def download_request(client, dataset, schema, symbols, stype_in, start, end, output_path):
    """Downloads the data into a compressed DBN file (zstd).

    The file is first written under a temporary name, then renamed.
    So a final file that exists is always complete (resumable script).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".part")
    client.timeseries.get_range(
        dataset=dataset, schema=schema, symbols=symbols,
        stype_in=stype_in, start=start, end=end,
        path=str(temporary_path),
    )
    temporary_path.rename(output_path)


def compute_sha256(file_path):
    """Computes the sha256 of a file, in 8 MB blocks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def append_to_manifest(manifest_path, row):
    """Adds a line to MANIFEST.csv. Creates the file with the header if it does not exist."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def make_manifest_row(dataset, schema, symbols, start, end, output_path, estimated_cost_usd):
    """Builds the MANIFEST line for a downloaded file."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    row = {
        "source": "databento",
        "dataset": dataset,
        "schema": schema,
        "symbols": "-".join(symbols),
        "start": start,
        "end": end,
        "path": str(output_path),
        "bytes_on_disk": output_path.stat().st_size,
        "sha256": compute_sha256(output_path),
        "estimated_cost_usd": round(estimated_cost_usd, 4),
        "downloaded_at_utc": now_utc,
    }
    return row
