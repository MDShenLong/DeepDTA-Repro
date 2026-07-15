"""Deterministic split algorithms and immutable index-file serialization."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from deepdta_repro.data_download import sha256_file
from deepdta_repro.davis_audit import load_fold_indices
from deepdta_repro.prepare import _require_exact_fields


@dataclass(frozen=True)
class SplitConfig:
    split_name: str
    seed: int
    label_column: str
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    smiles_max_length: int
    protein_max_length: int
    padding_side: str
    truncation_side: str
    group_column: str | None
    source_sample_sha256: str
    candidate_searches: int


def load_split_config(path: Path) -> SplitConfig:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Split configuration must be a YAML mapping: {path}")
    expected = set(SplitConfig.__dataclass_fields__)
    _require_exact_fields(value, expected, path)
    if not isinstance(value["split_name"], str) or not value["split_name"]:
        raise ValueError("split_name must be a non-empty string")
    if type(value["seed"]) is not int or value["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    for field_name in ("train_fraction", "validation_fraction", "test_fraction"):
        if type(value[field_name]) not in {int, float} or not 0 < value[field_name] < 1:
            raise ValueError(f"{field_name} must be a number strictly between 0 and 1")
    total = sum(value[name] for name in ("train_fraction", "validation_fraction", "test_fraction"))
    if not np.isclose(total, 1.0, atol=1e-9):
        raise ValueError("train/validation/test fractions must sum to 1")
    if value["label_column"] != "pkd":
        raise ValueError("Stage 3 split label_column must be 'pkd'")
    if value["padding_side"] not in {"left", "right"} or value["truncation_side"] not in {"left", "right"}:
        raise ValueError("padding_side and truncation_side must be left or right")
    if type(value["smiles_max_length"]) is not int or value["smiles_max_length"] <= 0:
        raise ValueError("smiles_max_length must be a positive integer")
    if type(value["protein_max_length"]) is not int or value["protein_max_length"] <= 0:
        raise ValueError("protein_max_length must be a positive integer")
    if value["group_column"] is not None and not isinstance(value["group_column"], str):
        raise ValueError("group_column must be null or a string")
    source_hash = value["source_sample_sha256"]
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ValueError("source_sample_sha256 must be a 64-character SHA-256")
    if type(value["candidate_searches"]) is not int or value["candidate_searches"] < 0:
        raise ValueError("candidate_searches must be a non-negative integer")
    return SplitConfig(**value)


def _allocate_counts(total: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    raw = np.asarray(fractions) * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:remainder]] += 1
    return tuple(int(value) for value in counts)


def random_split_indices(
    sample_count: int,
    *,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int,
) -> dict[str, np.ndarray]:
    """Split samples without label stratification using a fixed permutation."""
    if sample_count < 3:
        raise ValueError("At least three samples are required")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    sizes = _allocate_counts(sample_count, fractions)
    if any(size == 0 for size in sizes):
        raise ValueError("Every partition must contain at least one sample")
    permutation = np.random.default_rng(seed).permutation(sample_count)
    train_end = sizes[0]
    validation_end = train_end + sizes[1]
    return {
        "train": np.sort(permutation[:train_end]),
        "validation": np.sort(permutation[train_end:validation_end]),
        "test": np.sort(permutation[validation_end:]),
    }


def _closest_prefix(cumulative: np.ndarray, target: float, max_index: int) -> int:
    candidates = np.arange(1, max_index + 1)
    return int(candidates[np.argmin(np.abs(cumulative[candidates - 1] - target))])


def grouped_split_indices(
    table: pd.DataFrame,
    group_column: str,
    *,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int,
    candidate_searches: int = 2000,
) -> dict[str, np.ndarray]:
    """Choose group-disjoint partitions using size-only deterministic search.

    Candidate permutations are scored solely by deviation from target sample
    counts. Affinity labels are never inspected.
    """
    if group_column not in table:
        raise ValueError(f"Missing group column: {group_column}")
    sizes = table.groupby(group_column, sort=True).size()
    groups = sizes.index.to_numpy(dtype=object)
    group_sizes = sizes.to_numpy(dtype=np.int64)
    if len(groups) < 3:
        raise ValueError("At least three groups are required")
    if candidate_searches <= 0:
        raise ValueError("candidate_searches must be positive for grouped splits")
    targets = np.asarray(fractions) * len(table)
    rng = np.random.default_rng(seed)
    best: tuple[float, tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]] | None = None
    for _ in range(candidate_searches):
        order = rng.permutation(len(groups))
        ordered_groups = groups[order]
        ordered_sizes = group_sizes[order]
        cumulative = np.cumsum(ordered_sizes)
        test_count = _closest_prefix(cumulative, targets[2], len(groups) - 2)
        remaining_groups = ordered_groups[test_count:]
        remaining_sizes = ordered_sizes[test_count:]
        validation_count = _closest_prefix(
            np.cumsum(remaining_sizes), targets[1], len(remaining_groups) - 1
        )
        test_groups = tuple(sorted(ordered_groups[:test_count]))
        validation_groups = tuple(sorted(remaining_groups[:validation_count]))
        train_groups = tuple(sorted(remaining_groups[validation_count:]))
        test_size = int(ordered_sizes[:test_count].sum())
        validation_size = int(remaining_sizes[:validation_count].sum())
        counts = np.asarray(
            [len(table) - test_size - validation_size, validation_size, test_size]
        )
        score = float(np.abs(counts - targets).sum())
        candidate = (score, train_groups, validation_groups, test_groups)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return {
        name: np.sort(
            table.loc[table[group_column].isin(group_values), "valid_pair_index"].to_numpy(
                dtype=np.int64
            )
        )
        for name, group_values in zip(
            ("train", "validation", "test"), best[1:], strict=True
        )
    }


def official_setting1_indices(raw_directory: Path) -> list[dict[str, np.ndarray]]:
    """Construct five train/validation variants around the fixed official test."""
    train_folds = load_fold_indices(raw_directory / "folds" / "train_fold_setting1.txt")
    test = np.sort(
        np.asarray(
            load_fold_indices(raw_directory / "folds" / "test_fold_setting1.txt"),
            dtype=np.int64,
        )
    )
    variants: list[dict[str, np.ndarray]] = []
    for validation_number in range(5):
        train = np.sort(
            np.asarray(
                [
                    index
                    for fold_number, fold in enumerate(train_folds)
                    if fold_number != validation_number
                    for index in fold
                ],
                dtype=np.int64,
            )
        )
        validation = np.sort(np.asarray(train_folds[validation_number], dtype=np.int64))
        variants.append({"train": train, "validation": validation, "test": test})
    return variants


def write_split_file(table: pd.DataFrame, indices: np.ndarray, path: Path) -> str:
    """Write stable sample identifiers and valid-pair indices with LF endings."""
    subset = table.iloc[np.asarray(indices, dtype=np.int64)][
        ["sample_id", "valid_pair_index"]
    ].sort_values("valid_pair_index", kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        subset.to_csv(handle, index=False, lineterminator="\n")
    return sha256_file(path)


def read_split_file(table: pd.DataFrame, path: Path) -> np.ndarray:
    """Read a frozen index file and verify IDs against the source sample table."""
    split = pd.read_csv(path)
    if list(split.columns) != ["sample_id", "valid_pair_index"]:
        raise ValueError(f"Unexpected split columns in {path}")
    indices = split["valid_pair_index"].to_numpy(dtype=np.int64)
    if len(indices) != len(np.unique(indices)):
        raise ValueError(f"Duplicate valid_pair_index values in {path}")
    if np.any(indices < 0) or np.any(indices >= len(table)):
        raise ValueError(f"Out-of-range valid_pair_index in {path}")
    expected_ids = table.iloc[indices]["sample_id"].to_numpy()
    if not np.array_equal(expected_ids, split["sample_id"].to_numpy()):
        raise ValueError(f"sample_id does not match valid_pair_index in {path}")
    return indices


def environment_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def write_metadata(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def freeze_standard_split(
    table: pd.DataFrame,
    partitions: Mapping[str, np.ndarray],
    output_directory: Path,
    config: SplitConfig,
    audit: dict[str, Any],
) -> dict[str, Any]:
    file_records: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        filename = f"{name}.csv"
        file_hash = write_split_file(table, partitions[name], output_directory / filename)
        file_records[filename] = {
            "sha256": file_hash,
            "sample_count": len(partitions[name]),
        }
    metadata = {
        "schema_version": 1,
        "split_name": config.split_name,
        "generated_time_utc": datetime.now(UTC).isoformat(),
        "configuration": asdict(config),
        "environment": environment_versions(),
        "source_sample_sha256": config.source_sample_sha256,
        "files": file_records,
        "leakage_audit": audit,
        "training_contract": "Training code must read these files and must not resplit.",
    }
    write_metadata(output_directory / "metadata.json", metadata)
    return metadata


def freeze_official_split(
    table: pd.DataFrame,
    variants: list[dict[str, np.ndarray]],
    output_directory: Path,
    config: SplitConfig,
    audits: list[dict[str, Any]],
) -> dict[str, Any]:
    file_records: dict[str, Any] = {}
    for fold_number, partitions in enumerate(variants):
        for partition_name in ("train", "validation"):
            filename = f"fold_{fold_number}_{partition_name}.csv"
            file_records[filename] = {
                "sha256": write_split_file(
                    table, partitions[partition_name], output_directory / filename
                ),
                "sample_count": len(partitions[partition_name]),
            }
    test_filename = "test.csv"
    file_records[test_filename] = {
        "sha256": write_split_file(table, variants[0]["test"], output_directory / test_filename),
        "sample_count": len(variants[0]["test"]),
    }
    metadata = {
        "schema_version": 1,
        "split_name": config.split_name,
        "generated_time_utc": datetime.now(UTC).isoformat(),
        "configuration": asdict(config),
        "environment": environment_versions(),
        "source_sample_sha256": config.source_sample_sha256,
        "official_structure": (
            "For outer fold i, official training fold i is validation, the other "
            "four official training folds are train, and test.csv is always fixed."
        ),
        "files": file_records,
        "fold_leakage_audits": audits,
        "training_contract": "Never use test.csv for model or hyperparameter selection.",
    }
    write_metadata(output_directory / "metadata.json", metadata)
    return metadata
