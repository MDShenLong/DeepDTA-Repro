"""Download the official DeepDTA Davis source files with provenance metadata."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from deepdta_repro.data_download import (
    DownloadError,
    download_davis_dataset,
    manual_download_instructions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="DeepDTA-Repro project root",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raw_root = args.project_root / "data" / "raw"
    manifest_path = raw_root / "data_manifest.json"
    try:
        manifest = download_davis_dataset(
            raw_root, manifest_path, timeout_seconds=args.timeout
        )
    except DownloadError as exc:
        logging.error("%s", exc)
        print(manual_download_instructions(raw_root))
        return 1
    print(f"Verified {len(manifest['files'])} files; manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
