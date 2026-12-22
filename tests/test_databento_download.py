"""Tests of the download functions that need no network."""

import csv
import pathlib

from src.ingestion import databento_download


def test_raw_path_layout():
    """The raw path follows data/raw/databento/<dataset>/<schema>/<symbol>/<start>_<end>.dbn.zst."""
    path = databento_download.build_raw_path(
        "data/raw", "GLBX.MDP3", "mbo", ["NQH5"],
        "2025-02-02T23:00:00Z", "2025-02-07T22:00:00Z",
    )
    expected = pathlib.Path("data/raw/databento/GLBX.MDP3/mbo/NQH5/20250202T2300_20250207T2200.dbn.zst")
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
