"""Shared synthetic Davis-like fixtures for split and leakage tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deepdta_repro.data import protein_sequence_identity, stable_sample_id
from deepdta_repro.davis_audit import kd_nm_to_pkd


@pytest.fixture
def synthetic_sample_table() -> pd.DataFrame:
    records = []
    drug_ids = [f"D{index}" for index in range(6)]
    protein_records = [
        ("P0", "ACD"),
        ("P1", "ACD"),
        ("P2", "EFG"),
        ("P3", "HIK"),
        ("P4", "LMN"),
        ("P5", "QRS"),
    ]
    valid_index = 0
    for row, drug_id in enumerate(drug_ids):
        for column, (protein_id, sequence) in enumerate(protein_records):
            sequence_hash, group_id = protein_sequence_identity(sequence)
            kd = float(valid_index + 1)
            records.append(
                {
                    "sample_id": stable_sample_id(drug_id, protein_id, row, column),
                    "matrix_row_index": row,
                    "matrix_col_index": column,
                    "valid_pair_index": valid_index,
                    "drug_id": drug_id,
                    "protein_id": protein_id,
                    "canonical_smiles": "C" * (row + 1),
                    "protein_sequence": sequence,
                    "protein_sequence_hash": sequence_hash,
                    "protein_sequence_group_id": group_id,
                    "kd_nm": kd,
                    "pkd": float(kd_nm_to_pkd([kd])[0]),
                }
            )
            valid_index += 1
    return pd.DataFrame(records)
