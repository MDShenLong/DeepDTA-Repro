"""Error stratification and test-composition diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def attach_prediction_diagnostics(
    table: pd.DataFrame,
    test_indices: np.ndarray,
    predictions: np.ndarray,
    train_indices: np.ndarray,
    *,
    protein_max_length: int = 1500,
) -> pd.DataFrame:
    if len(test_indices) != len(predictions):
        raise ValueError("Test indices and predictions must have equal length")
    test = table.iloc[test_indices].copy()
    test["prediction"] = np.asarray(predictions, dtype=np.float64)
    test["residual"] = test["pkd"] - test["prediction"]
    test["absolute_error"] = test["residual"].abs()
    test["squared_error"] = test["residual"] ** 2
    test["smiles_length"] = test["canonical_smiles"].str.len()
    test["protein_length"] = test["protein_sequence"].str.len()
    test["protein_truncated"] = test["protein_length"] > protein_max_length
    train = table.iloc[train_indices]
    drug_frequency = train["drug_id"].value_counts()
    protein_frequency = train["protein_sequence_group_id"].value_counts()
    test["train_drug_frequency"] = test["drug_id"].map(drug_frequency).fillna(0).astype(int)
    test["train_protein_group_frequency"] = (
        test["protein_sequence_group_id"].map(protein_frequency).fillna(0).astype(int)
    )
    try:
        # Davis has a large point mass at pKd=5, so duplicate quantile edges
        # must be merged instead of assigning a misleading four-bin label set.
        test["pkd_quantile_bin"] = pd.qcut(test["pkd"], q=4, duplicates="drop")
    except ValueError:
        test["pkd_quantile_bin"] = "insufficient_unique_values"
    return test


def grouped_error_summary(frame: pd.DataFrame, group_column: str) -> pd.DataFrame:
    if group_column not in frame:
        raise ValueError(f"Missing diagnostic group: {group_column}")
    return (
        frame.groupby(group_column, observed=True, dropna=False)
        .agg(
            sample_count=("sample_id", "size"),
            rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
            mae=("absolute_error", "mean"),
            mean_residual=("residual", "mean"),
        )
        .reset_index()
    )


def distribution_summary(values: pd.Series) -> dict[str, float | int]:
    data = values.to_numpy(dtype=np.float64)
    return {
        "count": len(data),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "min": float(np.min(data)),
        "q25": float(np.quantile(data, 0.25)),
        "median": float(np.median(data)),
        "q75": float(np.quantile(data, 0.75)),
        "max": float(np.max(data)),
    }
