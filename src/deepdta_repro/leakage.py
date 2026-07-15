"""Leakage and integrity audits for frozen Davis partitions."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping

import numpy as np
import pandas as pd

from deepdta_repro.davis_audit import kd_nm_to_pkd


def _values_shared_across_partitions(
    table: pd.DataFrame, partitions: Mapping[str, np.ndarray], column: str
) -> set[str]:
    owners: dict[str, set[str]] = {}
    for partition_name, indices in partitions.items():
        for value in table.iloc[indices][column].astype(str).unique():
            owners.setdefault(value, set()).add(partition_name)
    return {value for value, partition_names in owners.items() if len(partition_names) > 1}


def audit_partitions(
    table: pd.DataFrame,
    partitions: Mapping[str, np.ndarray],
    *,
    isolation_column: str | None = None,
) -> dict[str, Any]:
    """Assert sample integrity and optionally group isolation across partitions."""
    required = {"train", "validation", "test"}
    if set(partitions) != required:
        raise ValueError(f"Partitions must be exactly {sorted(required)}")
    expected = set(range(len(table)))
    sets: dict[str, set[int]] = {}
    for name, indices in partitions.items():
        array = np.asarray(indices, dtype=np.int64)
        if len(array) != len(np.unique(array)):
            raise ValueError(f"Duplicate sample indices within {name}")
        if np.any(array < 0) or np.any(array >= len(table)):
            raise ValueError(f"Out-of-range sample index within {name}")
        sets[name] = set(int(index) for index in array)
    overlaps = {
        f"{left}_{right}": len(sets[left] & sets[right])
        for left, right in combinations(("train", "validation", "test"), 2)
    }
    if any(overlaps.values()):
        raise ValueError(f"Sample leakage detected: {overlaps}")
    union = set().union(*sets.values())
    if union != expected:
        raise ValueError(f"Partitions do not cover the sample table: {len(union)}/{len(expected)}")
    if table["sample_id"].duplicated().any():
        raise ValueError("Source sample_id values are not unique")
    expected_pkd = kd_nm_to_pkd(table["kd_nm"].to_numpy())
    if not np.allclose(expected_pkd, table["pkd"].to_numpy(), rtol=0.0, atol=1e-12):
        raise ValueError("pKd label integrity check failed")

    shared = {
        column: len(_values_shared_across_partitions(table, partitions, column))
        for column in (
            "drug_id",
            "protein_id",
            "protein_sequence_group_id",
            "protein_sequence_hash",
        )
    }
    if isolation_column and shared[isolation_column] != 0:
        raise ValueError(f"{isolation_column} leaks across partitions")
    if isolation_column == "protein_sequence_group_id" and shared["protein_sequence_hash"] != 0:
        raise ValueError("Identical protein sequences leak across cold-protein partitions")

    partition_statistics: dict[str, Any] = {}
    for name, indices in partitions.items():
        subset = table.iloc[indices]
        partition_statistics[name] = {
            "sample_count": len(subset),
            "drug_count": int(subset["drug_id"].nunique()),
            "protein_id_count": int(subset["protein_id"].nunique()),
            "protein_sequence_group_count": int(
                subset["protein_sequence_group_id"].nunique()
            ),
            "pkd_min": float(subset["pkd"].min()),
            "pkd_mean": float(subset["pkd"].mean()),
            "pkd_max": float(subset["pkd"].max()),
        }
    return {
        "sample_overlap_counts": overlaps,
        "union_sample_count": len(union),
        "expected_sample_count": len(expected),
        "complete_coverage": True,
        "sample_id_unique": True,
        "pkd_label_integrity": True,
        "shared_across_partitions": shared,
        "isolation_column": isolation_column,
        "isolation_passed": isolation_column is None or shared[isolation_column] == 0,
        "partition_statistics": partition_statistics,
    }
