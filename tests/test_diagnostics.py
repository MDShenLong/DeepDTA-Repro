from __future__ import annotations

import numpy as np
import pandas as pd

from deepdta_repro.diagnostics import attach_prediction_diagnostics, grouped_error_summary


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "pkd": [5.0, 6.0, 7.0, 8.0],
            "drug_id": ["d1", "d1", "d2", "d3"],
            "protein_sequence_group_id": ["p1", "p2", "p1", "p3"],
            "canonical_smiles": ["CC", "CCC", "N", "CO"],
            "protein_sequence": ["A" * 100, "C" * 1501, "D" * 20, "E" * 2000],
        }
    )


def test_diagnostics_identify_truncation_and_training_frequency() -> None:
    result = attach_prediction_diagnostics(
        _table(), np.array([1, 3]), np.array([5.5, 8.5]), np.array([0, 2])
    )
    assert result["protein_truncated"].tolist() == [True, True]
    assert result["train_drug_frequency"].tolist() == [1, 0]
    assert result["train_protein_group_frequency"].tolist() == [0, 0]
    assert result["absolute_error"].tolist() == [0.5, 0.5]


def test_grouped_error_summary_reports_sample_counts() -> None:
    result = attach_prediction_diagnostics(
        _table(), np.array([0, 1, 2, 3]), np.array([5.0, 5.0, 8.0, 8.0]), np.array([0])
    )
    summary = grouped_error_summary(result, "protein_truncated")
    assert summary["sample_count"].sum() == 4
    assert set(summary["protein_truncated"]) == {False, True}


def test_pkd_quantile_bins_merge_duplicate_edges() -> None:
    table = pd.concat([_table().iloc[[0]]] * 8 + [_table().iloc[[1]], _table().iloc[[2]]], ignore_index=True)
    table["sample_id"] = [f"sample-{index}" for index in range(len(table))]
    result = attach_prediction_diagnostics(
        table, np.arange(len(table)), table.pkd.to_numpy(), np.array([0])
    )
    assert "insufficient_unique_values" not in result.pkd_quantile_bin.astype(str).tolist()
