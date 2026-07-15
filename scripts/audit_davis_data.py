"""Parse and audit downloaded Davis files without modifying the raw dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepdta_repro.davis_audit import (
    audit_davis,
    write_audit_report,
    write_distribution_figures,
    write_statistics_csv,
    write_summary_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    return parser.parse_args()


def main() -> int:
    root = parse_args().project_root
    raw_root = root / "data" / "raw"
    raw_directory = raw_root / "deepdta_davis"
    manifest_path = raw_root / "data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}; run scripts/download_data.py first"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    summary, ligands, proteins, matrix = audit_davis(raw_directory)
    metrics = root / "outputs" / "metrics"
    figures = root / "outputs" / "figures"
    write_summary_json(summary, metrics / "davis_data_summary.json")
    write_statistics_csv(ligands, proteins, metrics / "davis_entity_lengths.csv")
    write_distribution_figures(ligands, proteins, matrix, figures)
    write_audit_report(summary, manifest, root / "reports" / "davis_data_audit.md")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
