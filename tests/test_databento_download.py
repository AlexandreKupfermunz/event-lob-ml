"""Tests of the download functions that need no network."""

import csv
import hashlib
import pathlib

import pytest

from src.ingestion import databento_download


def test_raw_path_layout():
    """The raw path follows data/raw/databento/<dataset>/<schema>/<symbol>/<start>_<end>.dbn.zst."""
    path = databento_download.build_raw_path(
        "data/raw", "GLBX.MDP3", "mbo", ["NQH5"],
        "2025-02-02T00:00:00Z", "2025-02-07T22:00:00Z",
    )
    expected = pathlib.Path("data/raw/databento/GLBX.MDP3/mbo/NQH5/20250202T0000_20250207T2200.dbn.zst")
    assert path == expected


def test_manifest_header_written_once(tmp_path):
    """The MANIFEST header is written only when the file is created."""
    manifest_path = tmp_path / "MANIFEST.csv"
    row = {column: "x" for column in databento_download.MANIFEST_COLUMNS}
    databento_download.append_to_manifest(manifest_path, row)
    databento_download.append_to_manifest(manifest_path, row)
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def test_sha256_known_value(tmp_path):
    """sha256 of 'abc' (known reference value)."""
    file_path = tmp_path / "abc.txt"
    file_path.write_bytes(b"abc")
    digest = databento_download.compute_sha256(file_path)
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class FakeBatch:
    """Fake Databento batch API: counts the paid jobs, can fail during the download."""

    def __init__(self, file_hash, failures):
        self.file_hash = file_hash
        self.failures = failures
        self.submit_count = 0

    def submit_job(self, **request):
        self.submit_count = self.submit_count + 1
        return {"id": "JOB-1"}

    def list_jobs(self, states):
        return [{"id": "JOB-1", "state": "done"}]

    def list_files(self, job_id):
        return [
            {"filename": "metadata.json", "hash": "sha256:0"},
            {"filename": "week.dbn.zst", "hash": "sha256:" + self.file_hash},
        ]

    def download(self, job_id, output_dir, filename_to_download):
        if self.failures > 0:
            self.failures = self.failures - 1
            raise ConnectionError("network cut")
        path = pathlib.Path(output_dir) / job_id / filename_to_download
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"abc")
        return [path]


class FakeClient:
    """Fake client that only has the batch API."""

    def __init__(self, batch):
        self.batch = batch


def run_fake_download(batch, output_path):
    """Runs download_request with the fake client."""
    databento_download.download_request(
        FakeClient(batch), "GLBX.MDP3", "mbo", ["NQH5"], "raw_symbol",
        "2025-02-02T00:00:00Z", "2025-02-07T22:00:00Z", output_path,
    )


def test_restart_does_not_pay_twice(tmp_path):
    """After a network cut, the second run reuses the job already paid."""
    batch = FakeBatch(hashlib.sha256(b"abc").hexdigest(), failures=1)
    output_path = tmp_path / "mbo" / "week.dbn.zst"
    with pytest.raises(ConnectionError):
        run_fake_download(batch, output_path)
    assert not output_path.exists()
    run_fake_download(batch, output_path)
    assert output_path.read_bytes() == b"abc"
    assert batch.submit_count == 1


def test_wrong_checksum_is_rejected(tmp_path):
    """A corrupted file never gets the final name."""
    batch = FakeBatch("wrong", failures=0)
    output_path = tmp_path / "week.dbn.zst"
    with pytest.raises(RuntimeError):
        run_fake_download(batch, output_path)
    assert not output_path.exists()
