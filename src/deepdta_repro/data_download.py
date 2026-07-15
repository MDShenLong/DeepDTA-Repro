"""Traceable and atomic download helpers for the official DeepDTA Davis data."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)

DATASET_NAME = "Davis (DeepDTA repository version)"
SOURCE_REPOSITORY = "https://github.com/hkmztrk/DeepDTA"
SOURCE_COMMIT = "a546a8433a6822e958f36171c4356ad6f414d623"
RAW_BASE_URL = (
    "https://raw.githubusercontent.com/hkmztrk/DeepDTA/"
    f"{SOURCE_COMMIT}/"
)
CITATION = (
    "Ozturk H, Ozgur A, Ozkirimli E. DeepDTA: deep drug-target binding "
    "affinity prediction. Bioinformatics. 2018;34(17):i821-i829. "
    "doi:10.1093/bioinformatics/bty593."
)


@dataclass(frozen=True)
class DownloadSpec:
    """A single immutable source file and its local destination."""

    source_path: str
    local_relative_path: str
    file_role: str
    expected_sha256: str | None = None

    @property
    def source_url(self) -> str:
        """Return the raw GitHub URL pinned to the source commit."""
        return RAW_BASE_URL + self.source_path


DOWNLOAD_SPECS = (
    DownloadSpec(
        "data/davis/ligands_can.txt",
        "deepdta_davis/ligands_can.txt",
        "ordered ligand-name to canonical-SMILES JSON dictionary",
        "141094d99510a52091d2ea1b05be7c1f66b2c5fcaeeeb261eaf4cbf2128bde6d",
    ),
    DownloadSpec(
        "data/davis/proteins.txt",
        "deepdta_davis/proteins.txt",
        "ordered protein-name to amino-acid-sequence JSON dictionary",
        "187cedeee10cd3b58af915a2861a5ed0c4ff42a2d728f4dea5e0b47e3d75b291",
    ),
    DownloadSpec(
        "data/davis/Y",
        "deepdta_davis/Y",
        "pickled NumPy drug-by-protein Kd matrix in nM",
        "9855c4f234ec6dd18295b0e0cd6ee54214cafa908c6eb1d447b47d454fc0294a",
    ),
    DownloadSpec(
        "data/davis/folds/train_fold_setting1.txt",
        "deepdta_davis/folds/train_fold_setting1.txt",
        "five official training/validation fold index lists",
        "bb7a63b2178c40a4e2417bc701b95511407787fa5eabb6a43a695fe6bd722f56",
    ),
    DownloadSpec(
        "data/davis/folds/test_fold_setting1.txt",
        "deepdta_davis/folds/test_fold_setting1.txt",
        "fixed official test index list",
        "c97589fa2fae318b01870854af0ab6fdd155dd38524cc6ac1d0319418ac6d568",
    ),
    DownloadSpec(
        "data/README.md",
        "deepdta_davis/README.md",
        "official DeepDTA data format and transformation documentation",
        "d9e9dc9091e5915e520b394eb1950726c8073421ac8d443b6382fcc4534283a3",
    ),
)


class DownloadError(RuntimeError):
    """Raised when a source file cannot be safely downloaded."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file SHA-256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_html(path: Path) -> bool:
    """Detect common HTML responses accidentally returned for raw file URLs."""
    with path.open("rb") as handle:
        prefix = handle.read(512).lstrip().lower()
    return prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    timeout_seconds: float = 30.0,
) -> tuple[str, bool]:
    """Download to a temporary file and atomically replace the destination.

    Returns the SHA-256 and whether network transfer occurred. An existing file
    is reused only when its SHA-256 matches the supplied expected value.
    """
    if destination.exists() and expected_sha256:
        current_hash = sha256_file(destination)
        if current_hash == expected_sha256:
            LOGGER.info("Reusing verified file: %s", destination)
            return current_hash, False
        LOGGER.warning("Existing file hash mismatch; downloading again: %s", destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".download",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            request = Request(url, headers={"User-Agent": "DeepDTA-Repro/0.1"})
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
                shutil.copyfileobj(response, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())

        if temporary_path.stat().st_size == 0:
            raise DownloadError(f"Downloaded an empty response from {url}")
        if _looks_like_html(temporary_path):
            raise DownloadError(f"Refusing HTML content returned by raw URL: {url}")

        downloaded_hash = sha256_file(temporary_path)
        if expected_sha256 and downloaded_hash != expected_sha256:
            raise DownloadError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, "
                f"received {downloaded_hash}"
            )
        os.replace(temporary_path, destination)
        temporary_path = None
        return downloaded_hash, True
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise DownloadError(f"Failed to download {url}: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_existing_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        raise DownloadError(f"Cannot read existing manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DownloadError(f"Manifest must contain a JSON object: {path}")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def download_davis_dataset(
    raw_root: Path,
    manifest_path: Path,
    *,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """Download the pinned DeepDTA Davis files and write a provenance manifest."""
    old_manifest = _read_existing_manifest(manifest_path)
    old_entries = {
        entry.get("local_relative_path"): entry
        for entry in old_manifest.get("files", [])
        if isinstance(entry, dict)
    }
    retrieval_time = datetime.now(UTC).isoformat()
    any_downloaded = False
    entries: list[dict[str, Any]] = []

    for spec in DOWNLOAD_SPECS:
        manifest_relative_path = f"data/raw/{spec.local_relative_path}"
        old_entry = old_entries.get(
            manifest_relative_path, old_entries.get(spec.local_relative_path, {})
        )
        expected_hash = old_entry.get("sha256") or spec.expected_sha256
        destination = raw_root / Path(spec.local_relative_path)
        file_hash, downloaded = download_file(
            spec.source_url,
            destination,
            expected_sha256=expected_hash,
            timeout_seconds=timeout_seconds,
        )
        any_downloaded |= downloaded
        file_time = retrieval_time if downloaded else old_entry.get(
            "retrieval_time_utc", retrieval_time
        )
        entries.append(
            {
                "dataset_name": DATASET_NAME,
                "dataset_version": SOURCE_COMMIT,
                "source_repository": SOURCE_REPOSITORY,
                "source_url": spec.source_url,
                "retrieval_time_utc": file_time,
                "local_relative_path": manifest_relative_path,
                "byte_size": destination.stat().st_size,
                "sha256": file_hash,
                "file_role": spec.file_role,
                "license_status": "unclear",
                "citation": CITATION,
                "notes": (
                    "Downloaded verbatim from an immutable GitHub commit; raw "
                    "data are excluded from Git. No explicit repository/data "
                    "license was found during this audit."
                ),
            }
        )

    manifest = {
        "dataset_name": DATASET_NAME,
        "dataset_version": SOURCE_COMMIT,
        "source_repository": SOURCE_REPOSITORY,
        "source_urls": [spec.source_url for spec in DOWNLOAD_SPECS],
        "retrieval_time_utc": (
            retrieval_time
            if any_downloaded
            else old_manifest.get("retrieval_time_utc", retrieval_time)
        ),
        "license_status": "unclear",
        "citation": CITATION,
        "files": entries,
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def manual_download_instructions(raw_root: Path) -> str:
    """Return explicit manual recovery instructions for network failures."""
    lines = [
        "Automatic download failed. Download these raw URLs in a browser and",
        f"place the files under: {raw_root.resolve()}",
    ]
    lines.extend(
        f"- {spec.source_url} -> {spec.local_relative_path}" for spec in DOWNLOAD_SPECS
    )
    lines.append("Then rerun the command to verify hashes and create the manifest.")
    return "\n".join(lines)
