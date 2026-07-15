"""Tests for traceable, atomic, and idempotent downloads."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import deepdta_repro.data_download as module
from deepdta_repro.data_download import DownloadSpec, download_davis_dataset, sha256_file


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "known.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_repeated_dataset_download_reuses_verified_file(
    tmp_path: Path, monkeypatch
) -> None:
    payload = b'{"drug": "CCO"}\n'
    spec = DownloadSpec("data/test.json", "deepdta_davis/test.json", "test")
    monkeypatch.setattr(module, "DOWNLOAD_SPECS", (spec,))

    calls = 0

    def fake_urlopen(request, timeout):
        del request, timeout
        nonlocal calls
        calls += 1
        return io.BytesIO(payload)

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    raw_root = tmp_path / "raw"
    manifest_path = raw_root / "data_manifest.json"
    first = download_davis_dataset(raw_root, manifest_path)
    first_manifest_bytes = manifest_path.read_bytes()

    def unexpected_urlopen(request, timeout):
        del request, timeout
        raise AssertionError("verified file should not be downloaded twice")

    monkeypatch.setattr(module, "urlopen", unexpected_urlopen)
    second = download_davis_dataset(raw_root, manifest_path)

    destination = raw_root / spec.local_relative_path
    assert calls == 1
    assert destination.read_bytes() == payload
    assert first == second
    assert manifest_path.read_bytes() == first_manifest_bytes
    assert not list(raw_root.rglob("*.download"))
    parsed = json.loads(first_manifest_bytes)
    assert parsed["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
