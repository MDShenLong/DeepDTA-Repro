"""Tests for deterministic random and group-isolated splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from deepdta_repro.splitting import (
    grouped_split_indices,
    random_split_indices,
    write_split_file,
)


def _assert_partition(samples: int, partitions: dict[str, np.ndarray]) -> None:
    sets = [set(values.tolist()) for values in partitions.values()]
    assert set.union(*sets) == set(range(samples))
    assert all(not left & right for index, left in enumerate(sets) for right in sets[index + 1 :])


def test_random_split_is_deterministic(synthetic_sample_table: pd.DataFrame) -> None:
    first = random_split_indices(len(synthetic_sample_table), seed=77)
    second = random_split_indices(len(synthetic_sample_table), seed=77)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    _assert_partition(len(synthetic_sample_table), first)


def test_cold_drug_has_no_group_leakage(synthetic_sample_table: pd.DataFrame) -> None:
    partitions = grouped_split_indices(
        synthetic_sample_table, "drug_id", seed=5, candidate_searches=100
    )
    drug_sets = {
        name: set(synthetic_sample_table.iloc[indices]["drug_id"])
        for name, indices in partitions.items()
    }
    assert not drug_sets["train"] & drug_sets["validation"]
    assert not drug_sets["train"] & drug_sets["test"]
    assert not drug_sets["validation"] & drug_sets["test"]
    _assert_partition(len(synthetic_sample_table), partitions)


def test_cold_protein_keeps_identical_sequences_together(
    synthetic_sample_table: pd.DataFrame,
) -> None:
    partitions = grouped_split_indices(
        synthetic_sample_table,
        "protein_sequence_group_id",
        seed=6,
        candidate_searches=100,
    )
    owners = {}
    for name, indices in partitions.items():
        subset = synthetic_sample_table.iloc[indices]
        for group in subset["protein_sequence_group_id"].unique():
            owners.setdefault(group, set()).add(name)
    assert all(len(partitions_for_group) == 1 for partitions_for_group in owners.values())
    p0_group = synthetic_sample_table.loc[
        synthetic_sample_table["protein_id"] == "P0", "protein_sequence_group_id"
    ].iloc[0]
    p1_group = synthetic_sample_table.loc[
        synthetic_sample_table["protein_id"] == "P1", "protein_sequence_group_id"
    ].iloc[0]
    assert p0_group == p1_group


def test_split_file_hash_is_stable(
    tmp_path: Path, synthetic_sample_table: pd.DataFrame
) -> None:
    indices = np.asarray([0, 2, 4], dtype=np.int64)
    first = write_split_file(synthetic_sample_table, indices, tmp_path / "a.csv")
    second = write_split_file(synthetic_sample_table, indices, tmp_path / "b.csv")
    assert first == second
