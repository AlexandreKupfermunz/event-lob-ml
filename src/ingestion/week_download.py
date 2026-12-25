"""Buys and downloads one week: NQ and ES, `definition` and `mbo`.

Each file is in one of three states:
- here:  downloaded and written in MANIFEST.csv. Nothing to do.
- paid:  a job exists, on the disk or in the account. It is downloaded, and not paid again.
- new:   to buy.
"""

import csv
import dataclasses
import pathlib

from src.calendars.weeks import FINAL_TEST, build_week_bounds
from src.ingestion import databento_download
from src.ingestion.spending import file_key, find_same_job

HERE = "here"
PAID = "paid"
NEW = "new"
LARGEST_PRICE_DIFFERENCE = 0.01      # share of the price


@dataclasses.dataclass
class FileRequest:
    """One file of the week."""

    schema: str
    contract: str
    start: str
    end: str
    path: pathlib.Path
    state: str = NEW
    cost_usd: float = 0.0
    messages: int = 0


def is_in_manifest(manifest_path, path):
    """True if the file has its line."""
    if not manifest_path.exists():
        return False
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        return file_key(path) in [file_key(row["path"]) for row in csv.DictReader(handle)]


class WeekDownload:
    """The files of one week. `raw_root` is data/raw."""

    def __init__(self, client, config, week, raw_root, jobs):
        """jobs: the jobs of the account."""
        if week.role == FINAL_TEST:
            raise ValueError("This week is in the final test: it is not bought before phase 11")
        self.client = client
        self.config = config
        self.week = week
        self.raw_root = raw_root
        self.manifest_path = raw_root / "MANIFEST.csv"
        self.files = []
        for contract in week.contracts.values():
            for schema in config["schemas"]:
                self.files.append(self._describe_file(schema, contract, jobs))

    def _describe_file(self, schema, contract, jobs):
        """Finds the state of one file, and its price if it is new."""
        dataset = self.config["dataset"]
        start, end = build_week_bounds(self.week.sunday)
        path = databento_download.build_raw_path(self.raw_root, dataset, schema, [contract], start, end)
        request = FileRequest(schema, contract, start, end, path)
        # The prototype week has another end: only the start of the name counts.
        for existing_path in sorted(path.parent.glob(path.name.split("_")[0] + "_*.dbn.zst")):
            if is_in_manifest(self.manifest_path, existing_path):
                request.path = existing_path
                request.state = HERE
                return request
        estimate = databento_download.estimate_request(
            self.client, dataset, schema, [contract], self.config["stype_in"], start, end)
        request.cost_usd = estimate["cost_usd"]
        request.messages = estimate["record_count"]
        job_path = databento_download.build_job_path(path)
        if not job_path.exists():
            job = find_same_job(jobs, dataset, schema, contract, start, end)
            if job is not None:
                databento_download.save_job(job_path, job["id"], request.cost_usd, job["cost_usd"])
        if job_path.exists():
            request.state = PAID
        return request

    def price(self):
        """Price of the new files only."""
        return sum(request.cost_usd for request in self.files if request.state == NEW)

    def is_complete(self):
        """True if every file is here."""
        return all(request.state == HERE for request in self.files)

    def describe(self):
        """One line of text per file."""
        lines = ["{:12s}{:8s}{:>14s}{:>10s}  {}".format("Schema", "", "Messages", "$", "State")]
        for request in self.files:
            messages = ""
            cost = ""
            if request.state != HERE:
                messages = "{:,}".format(request.messages)
                cost = "{:.2f}".format(request.cost_usd)
            lines.append("{:12s}{:8s}{:>14s}{:>10s}  {}".format(
                request.schema, request.contract, messages, cost, request.state))
        return lines

    def download(self):
        """Downloads every missing file. Only now, new jobs are paid."""
        for request in self.files:
            if request.state != HERE:
                print("Downloading", request.schema, request.contract, flush=True)
                self._download_file(request)

    def _download_file(self, request):
        """One file: job, download, checksum, line in the MANIFEST, real price."""
        dataset = self.config["dataset"]
        # The file can be complete without its line, after a stop between the two.
        if not request.path.exists():
            databento_download.download_request(
                self.client, dataset, request.schema, [request.contract], self.config["stype_in"], request.start,
                request.end, request.path, request.cost_usd)
        row = databento_download.make_manifest_row(
            dataset, request.schema, [request.contract], request.start, request.end, request.path, request.cost_usd)
        databento_download.append_to_manifest(self.manifest_path, row)
        request.state = HERE
        print("  OK, {:,} bytes".format(row["bytes_on_disk"]), flush=True)
        self._save_billed_price(request)

    def _save_billed_price(self, request):
        """Compares the price that was billed with the one that was shown."""
        job_path = databento_download.build_job_path(request.path)
        job_id = databento_download.read_job_id(job_path)
        billed = self.client.batch.get_job_details(job_id)["cost_usd"]
        databento_download.save_job(job_path, job_id, request.cost_usd, billed)
        if billed is not None and billed > request.cost_usd * (1 + LARGEST_PRICE_DIFFERENCE) + 0.01:
            print("  WARNING: billed ${:.2f}, shown ${:.2f}".format(billed, request.cost_usd))
