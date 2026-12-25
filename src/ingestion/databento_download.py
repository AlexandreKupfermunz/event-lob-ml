"""Databento download: estimate first, then download, and write everything in the MANIFEST.

Project rule: never download without having seen the estimated cost.
"""

import csv
import datetime
import hashlib
import json
import pathlib
import time

MANIFEST_COLUMNS = [
    "source", "dataset", "schema", "symbols", "start", "end",
    "path", "bytes_on_disk", "sha256", "estimated_cost_usd", "downloaded_at_utc",
]


def build_raw_path(raw_root, dataset, schema, symbols, start, end):
    """Builds the raw file path, for example
    data/raw/databento/GLBX.MDP3/mbo/NQH5/20250202T0000_20250207T2200.dbn.zst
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


def build_job_path(output_path):
    """Small file next to the data file, with the id and the price of its job."""
    return output_path.with_name(output_path.name + ".job.json")


def save_job(job_path, job_id, estimated_cost_usd=None, billed_cost_usd=None):
    """Remembers a job that is paid. A price is None when it is not known."""
    content = {"job_id": job_id, "estimated_cost_usd": estimated_cost_usd, "billed_cost_usd": billed_cost_usd}
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(content), encoding="utf-8")


def read_job_id(job_path):
    """Id of the job of a file."""
    return json.loads(job_path.read_text(encoding="utf-8"))["job_id"]


def get_or_submit_job(client, dataset, schema, symbols, stype_in, start, end, job_path, estimated_cost_usd=None):
    """Returns the batch job id. Submits a new job only if none was saved before.

    Submitting a job costs money, once. The job id is saved on disk right away,
    so a restarted script reuses the same job and does not pay again.
    """
    if job_path.exists():
        job_id = read_job_id(job_path)
        print("  Reusing the job already paid:", job_id)
        return job_id

    job = client.batch.submit_job(
        dataset=dataset, schema=schema, symbols=symbols,
        stype_in=stype_in, start=start, end=end,
        encoding="dbn", compression="zstd",
        split_duration="none", delivery="download",
    )
    save_job(job_path, job["id"], estimated_cost_usd)
    print("  Job submitted:", job["id"])
    return job["id"]


def get_job_state(client, job_id):
    """Reads the state of a job: queued, processing, done or expired."""
    jobs = client.batch.list_jobs(states=["queued", "processing", "done", "expired"])
    for job in jobs:
        if job["id"] == job_id:
            return job["state"]
    raise RuntimeError("Job not found: " + job_id + ". Check the Download center in the portal.")


def wait_until_done(client, job_id, poll_seconds=10, timeout_seconds=7200):
    """Waits until Databento has prepared the files of the job."""
    waited_seconds = 0
    while waited_seconds <= timeout_seconds:
        state = get_job_state(client, job_id)
        if state == "done":
            return
        if state == "expired":
            raise RuntimeError("Job expired: " + job_id + ". A new job would be paid again.")
        print("  Job state:", state)
        time.sleep(poll_seconds)
        waited_seconds = waited_seconds + poll_seconds
    raise RuntimeError("Job still not ready. Run the script again later: it will reuse the job.")


def find_data_file(files):
    """Finds the single .dbn.zst file in the list of files of a job."""
    data_files = []
    for file_details in files:
        if file_details["filename"].endswith(".dbn.zst"):
            data_files.append(file_details)
    if len(data_files) != 1:
        raise RuntimeError("Expected 1 data file in the job, found " + str(len(data_files)))
    return data_files[0]


def download_request(client, dataset, schema, symbols, stype_in, start, end, output_path, estimated_cost_usd=None):
    """Downloads one request with a Databento batch job.

    Why batch and not streaming: streaming is billed per byte sent, so a restart
    is paid again. A batch job is billed once and stays available for 30 days.
    The final name is given only after the checksum is verified,
    so a final file that exists is always complete.
    """
    job_path = build_job_path(output_path)
    job_id = get_or_submit_job(
        client, dataset, schema, symbols, stype_in, start, end, job_path, estimated_cost_usd,
    )
    wait_until_done(client, job_id)

    data_file = find_data_file(client.batch.list_files(job_id))
    downloaded_paths = client.batch.download(
        job_id=job_id,
        output_dir=output_path.parent,
        filename_to_download=data_file["filename"],
    )
    downloaded_path = pathlib.Path(downloaded_paths[0])

    expected_sha256 = data_file["hash"].replace("sha256:", "")
    if compute_sha256(downloaded_path) != expected_sha256:
        raise RuntimeError("Wrong checksum: " + str(downloaded_path) + ". Delete it and run again.")
    downloaded_path.rename(output_path)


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
