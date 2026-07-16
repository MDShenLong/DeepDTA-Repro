"""One-command reproducibility and delivery audit for DeepDTA-Repro."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pandas as pd
import torch

from deepdta_repro.data_download import sha256_file
from deepdta_repro.dataset import load_frozen_split


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ARTIFACT_HASHES = {
    "outputs/metrics/experiment_results.json":
        "11386c5013fc69456981be2042f05124ed651a3d49339cba8f9ef025f35b561a",
    "outputs/stage5/analysis/ensemble_and_baseline_metrics.csv":
        "f82311a767ff0dc0c60bfea5581ea5e11d8ed40abb3360ea2db855ebb93a8fb7",
    "outputs/stage6/analysis/model_comparison.csv":
        "61583135da3885ed4c387254ed48c53f8569730f351aa7867168de20d0a8fdff",
    "data/splits/official_setting1/metadata.json":
        "44b38fb9df347af636b02261f7a82e6d526b0658549a7a579c2c5e41e5652ffc",
    "data/splits/random/metadata.json":
        "424f9facc2013cce380e8393d488cae443c7235bc5e2c3dd1eb29bc433e4fc96",
    "data/splits/cold_drug/metadata.json":
        "a4b56f5ae2058b8273c1c7f5241aa52db4983c684c581133c3f6b4f673026ee3",
    "data/splits/cold_protein/metadata.json":
        "56310dbc183c39563285649093b8ba37627354a798382ad257481d140b9414ed",
    "data/splits/scaffold/metadata.json":
        "af1e16773c49b92ba9b47d02866dd5c8584a0d222b8913543940d977ad345370",
}
REQUIRED_REPORTS = (
    "reports/final_reproducibility_audit.md",
    "reports/final_research_report.md",
    "reports/advisor_summary.md",
    "reports/advisor_presentation_outline.md",
    "reports/advisor_presentation_script.md",
    "reports/resume_project_description.md",
    "HANDOFF.md",
)


class Audit:
    def __init__(self) -> None:
        self.results: list[dict[str, str | bool]] = []

    def check(self, name: str, operation: Callable[[], str]) -> None:
        try:
            detail = operation()
            self.results.append({"check": name, "passed": True, "detail": detail})
            print(f"[PASS] {name}: {detail}")
        except Exception as error:  # noqa: BLE001 - an audit must report every failure
            self.results.append({"check": name, "passed": False, "detail": str(error)})
            print(f"[FAIL] {name}: {error}")


def _assert(condition: bool, message: str) -> str:
    if not condition:
        raise AssertionError(message)
    return message


def _verify_raw_manifest(root: Path) -> str:
    manifest = json.loads((root / "data/raw/data_manifest.json").read_text(encoding="utf-8"))
    for record in manifest["files"]:
        path = root / record["local_relative_path"]
        if not path.exists() or sha256_file(path) != record["sha256"]:
            raise AssertionError(f"raw hash mismatch: {record['local_relative_path']}")
    return f"{len(manifest['files'])} source files match the pinned manifest"


def _verify_splits(root: Path) -> str:
    total_files = 0
    for split in ("official_setting1", "random", "cold_drug", "cold_protein", "scaffold"):
        frozen = load_frozen_split(root, split)
        total_files += len(frozen.metadata["files"])
    return f"5 frozen protocols and {total_files} index files match metadata"


def _verify_final_table(root: Path) -> str:
    csv_path = root / "outputs/final/final_model_comparison.csv"
    json_path = root / "outputs/final/final_model_comparison.json"
    table = pd.read_csv(csv_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if len(table) != payload["record_count"] or len(table) != len(payload["records"]):
        raise AssertionError("CSV/JSON record counts differ")
    required = {"split", "model", "result_variant", "seed", "rmse", "mae", "r2",
                "pearson", "spearman", "ci", "parameter_count", "training_seconds",
                "training_device", "split_metadata_sha256", "config_id", "source_stage"}
    if not required.issubset(table.columns):
        raise AssertionError(f"missing columns: {sorted(required - set(table.columns))}")
    primary = table[table["is_primary_display"]]
    if len(primary) != 25:
        raise AssertionError("primary table must contain 5 models x 5 splits")
    source = pd.read_csv(root / "outputs/stage6/analysis/model_comparison.csv")
    mapping = {"DeepDTA-tuned": "DeepDTA"}
    for row in primary.itertuples(index=False):
        source_model = mapping.get(row.model, row.model)
        match = source[(source.split == row.split) & (source.model == source_model)]
        if len(match) != 1 or abs(float(match.iloc[0].rmse) - float(row.rmse)) > 1e-12:
            raise AssertionError(f"primary metric mismatch: {row.split}/{row.model}")
    return f"{len(table)} explicit records; 25 primary rows agree with Stage 6"


def _verify_expected_artifacts(root: Path) -> str:
    for relative, expected in EXPECTED_ARTIFACT_HASHES.items():
        if sha256_file(root / relative) != expected:
            raise AssertionError(f"historical result changed: {relative}")
    return f"{len(EXPECTED_ARTIFACT_HASHES)} historical result hashes unchanged"


def _verify_portability(root: Path) -> str:
    offenders: list[str] = []
    for path in (root / "configs").rglob("*"):
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json"}:
            text = path.read_text(encoding="utf-8")
            if ":\\" in text or ":/" in text:
                offenders.append(path.relative_to(root).as_posix())
    if offenders:
        raise AssertionError(f"absolute path in portable config: {offenders}")
    return "no Windows or POSIX absolute paths found in configuration files"


def _verify_git_payload(root: Path) -> str:
    completed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    )
    tracked = [Path(value.decode()) for value in completed.stdout.split(b"\0") if value]
    large = [str(path) for path in tracked if (root / path).is_file() and (root / path).stat().st_size > 1_000_000]
    forbidden = [str(path) for path in tracked if path.suffix in {".pt", ".pth"}]
    if large or forbidden:
        raise AssertionError(f"large={large}, checkpoint={forbidden}")
    return f"{len(tracked)} tracked files; no >1 MB files or checkpoints"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest for a faster audit")
    parser.add_argument("--allow-dirty", action="store_true", help="Do not fail on uncommitted changes")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    root = ROOT
    audit = Audit()
    print(f"DeepDTA-Repro audit\nroot={root}\npython={platform.python_version()} "
          f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    audit.check("repository root", lambda: _assert((root / ".git").exists(), str(root)))
    audit.check("raw source hashes", lambda: _verify_raw_manifest(root))
    audit.check("sample and frozen split hashes", lambda: _verify_splits(root))
    audit.check("historical result hashes", lambda: _verify_expected_artifacts(root))
    audit.check("authoritative final table", lambda: _verify_final_table(root))
    audit.check("required reports", lambda: _assert(
        all((root / path).exists() for path in REQUIRED_REPORTS),
        f"{len(REQUIRED_REPORTS)} handoff documents present",
    ))
    audit.check("portable configurations", lambda: _verify_portability(root))
    audit.check("Git payload policy", lambda: _verify_git_payload(root))
    if not args.allow_dirty:
        audit.check("clean working tree", lambda: _assert(
            not subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True,
                               capture_output=True, text=True).stdout.strip(),
            "working tree is clean",
        ))
    if not args.skip_tests:
        def run_tests() -> str:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"], cwd=root, text=True,
                capture_output=True,
            )
            if completed.returncode:
                raise AssertionError(completed.stdout + completed.stderr)
            summary = completed.stdout.strip().splitlines()[-1]
            return summary
        audit.check("critical automated tests", run_tests)
    passed = sum(bool(item["passed"]) for item in audit.results)
    payload = {
        "project_root": str(root), "python": platform.python_version(),
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "passed": passed, "total": len(audit.results), "results": audit.results,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDelivery status: {'PASS' if passed == len(audit.results) else 'FAIL'} "
          f"({passed}/{len(audit.results)})")
    return 0 if passed == len(audit.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
