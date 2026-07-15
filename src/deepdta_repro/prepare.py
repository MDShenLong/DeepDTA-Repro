"""Configuration and orchestration for local Davis sample preparation."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow
import yaml

from deepdta_repro.data import (
    build_davis_sample_table,
    build_protein_sequence_groups,
    write_dataframe_csv,
    write_sample_table,
)
from deepdta_repro.davis_audit import audit_davis
from deepdta_repro.encoding import create_protein_encoder, create_smiles_encoder


@dataclass(frozen=True)
class BaseConfig:
    seed: int
    label_column: str
    smiles_max_length: int
    protein_max_length: int
    padding_side: str
    truncation_side: str
    source_sample_sha256: str | None


def _require_exact_fields(value: dict[str, Any], expected: set[str], path: Path) -> None:
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown:
        raise ValueError(f"Unknown configuration fields in {path}: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Missing configuration fields in {path}: {sorted(missing)}")


def load_base_config(path: Path) -> BaseConfig:
    """Load base YAML with strict fields and actionable type errors."""
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    expected = {
        "seed",
        "label_column",
        "smiles_max_length",
        "protein_max_length",
        "padding_side",
        "truncation_side",
        "source_sample_sha256",
    }
    _require_exact_fields(value, expected, path)
    if type(value["seed"]) is not int or value["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    if value["label_column"] not in {"pkd", "kd_nm"}:
        raise ValueError("label_column must be 'pkd' or 'kd_nm'")
    for field_name in ("smiles_max_length", "protein_max_length"):
        if type(value[field_name]) is not int or value[field_name] <= 0:
            raise ValueError(f"{field_name} must be a positive integer")
    for field_name in ("padding_side", "truncation_side"):
        if value[field_name] not in {"left", "right"}:
            raise ValueError(f"{field_name} must be 'left' or 'right'")
    source_hash = value["source_sample_sha256"]
    if source_hash is not None and (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or any(char not in "0123456789abcdef" for char in source_hash)
    ):
        raise ValueError("source_sample_sha256 must be null or a lowercase SHA-256")
    return BaseConfig(**value)


def _distribution(lengths: np.ndarray, quantiles: tuple[float, ...]) -> dict[str, float]:
    result = {"max": float(np.max(lengths))}
    result.update({f"p{int(q * 100)}": float(np.quantile(lengths, q)) for q in quantiles})
    return result


def analyze_length_policy(table: pd.DataFrame) -> dict[str, Any]:
    """Quantify sequence lengths and candidate protein truncation impact."""
    drugs = table[["drug_id", "canonical_smiles"]].drop_duplicates()
    proteins = table[
        ["protein_id", "protein_sequence", "protein_sequence_group_id"]
    ].drop_duplicates()
    smiles_lengths = drugs["canonical_smiles"].str.len().to_numpy()
    protein_lengths = proteins["protein_sequence"].str.len().to_numpy()
    candidates: dict[str, Any] = {}
    for maximum in (1000, 1200, 1500, 2500, int(protein_lengths.max())):
        protein_ids = set(proteins.loc[protein_lengths > maximum, "protein_id"])
        groups = set(
            proteins.loc[protein_lengths > maximum, "protein_sequence_group_id"]
        )
        sample_count = int(table["protein_id"].isin(protein_ids).sum())
        candidates[str(maximum)] = {
            "truncated_protein_id_count": len(protein_ids),
            "truncated_unique_sequence_count": len(groups),
            "truncated_sample_count": sample_count,
            "sample_fraction": sample_count / len(table),
        }
    return {
        "smiles": _distribution(smiles_lengths, (0.95, 0.99)),
        "protein": _distribution(protein_lengths, (0.90, 0.95, 0.99)),
        "protein_candidates": candidates,
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def prepare_davis(project_root: Path, config: BaseConfig) -> dict[str, Any]:
    """Build local processed tables and fixed encoders; never alter raw files."""
    raw_directory = project_root / "data" / "raw" / "deepdta_davis"
    processed = project_root / "data" / "processed"
    audit_summary, _, _, _ = audit_davis(raw_directory)
    table = build_davis_sample_table(raw_directory)
    if len(table) != audit_summary["valid_pair_count"]:
        raise ValueError("Prepared sample count differs from the stage-2 audit")
    table_files = write_sample_table(table, processed)
    groups = build_protein_sequence_groups(table)
    group_hash = write_dataframe_csv(groups, processed / "protein_sequence_groups.csv")

    smiles_encoder = create_smiles_encoder(config.smiles_max_length)
    smiles_encoder.fit(table["canonical_smiles"].drop_duplicates().tolist())
    protein_encoder = create_protein_encoder(config.protein_max_length)
    protein_encoder.fit(table["protein_sequence"].drop_duplicates().tolist())
    smiles_encoder.save(processed / "encoders" / "smiles.json")
    protein_encoder.save(processed / "encoders" / "protein.json")

    length_analysis = analyze_length_policy(table)
    smiles_unknown = sorted(
        set(smiles_encoder.observed_characters) - set(smiles_encoder.characters)
    )
    protein_unknown = sorted(
        set(protein_encoder.observed_characters) - set(protein_encoder.characters)
    )
    summary = {
        "generated_time_utc": datetime.now(UTC).isoformat(),
        "configuration": asdict(config),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "sample_table": table_files,
        "protein_groups": {
            "path": "data/processed/protein_sequence_groups.csv",
            "sha256": group_hash,
            "protein_id_count": int(groups["protein_id"].nunique()),
            "sequence_group_count": int(groups["protein_sequence_group_id"].nunique()),
            "duplicate_group_count": int(
                groups.loc[groups["group_size"] > 1, "protein_sequence_group_id"].nunique()
            ),
        },
        "encoders": {
            "smiles": {
                **smiles_encoder.to_dict(),
                "unknown_observed_characters": smiles_unknown,
            },
            "protein": {
                **protein_encoder.to_dict(),
                "unknown_observed_characters": protein_unknown,
            },
        },
        "length_analysis": length_analysis,
    }
    _write_json(processed / "preparation_metadata.json", summary)
    _write_json(project_root / "outputs" / "metrics" / "encoding_summary.json", summary)
    return summary
