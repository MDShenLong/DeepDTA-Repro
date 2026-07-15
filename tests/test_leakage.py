"""Tests for reporting expected random overlap and enforcing cold isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deepdta_repro.leakage import audit_partitions
from deepdta_repro.splitting import grouped_split_indices, random_split_indices


def test_random_audit_reports_identity_overlap(
    synthetic_sample_table: pd.DataFrame,
) -> None:
    partitions = random_split_indices(len(synthetic_sample_table), seed=10)
    audit = audit_partitions(synthetic_sample_table, partitions)
    assert audit["complete_coverage"] is True
    assert audit["pkd_label_integrity"] is True
    assert audit["shared_across_partitions"]["drug_id"] > 0
    assert audit["shared_across_partitions"]["protein_sequence_group_id"] > 0


def test_cold_protein_audit_has_zero_sequence_leakage(
    synthetic_sample_table: pd.DataFrame,
) -> None:
    partitions = grouped_split_indices(
        synthetic_sample_table,
        "protein_sequence_group_id",
        seed=11,
        candidate_searches=100,
    )
    audit = audit_partitions(
        synthetic_sample_table,
        partitions,
        isolation_column="protein_sequence_group_id",
    )
    assert audit["shared_across_partitions"]["protein_sequence_group_id"] == 0
    assert audit["shared_across_partitions"]["protein_sequence_hash"] == 0


def test_audit_rejects_sample_intersection(synthetic_sample_table: pd.DataFrame) -> None:
    partitions = {
        "train": np.arange(0, 20),
        "validation": np.arange(19, 28),
        "test": np.arange(28, 36),
    }
    with pytest.raises(ValueError, match="Sample leakage"):
        audit_partitions(synthetic_sample_table, partitions)


def test_audit_rejects_sequence_group_leakage(
    synthetic_sample_table: pd.DataFrame,
) -> None:
    partitions = random_split_indices(len(synthetic_sample_table), seed=12)
    with pytest.raises(ValueError, match="protein_sequence_group_id"):
        audit_partitions(
            synthetic_sample_table,
            partitions,
            isolation_column="protein_sequence_group_id",
        )
