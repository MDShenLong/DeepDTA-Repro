"""Tests for tokenized affinity datasets and deterministic data loaders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from deepdta_repro.dataset import AffinityDataset, create_dataloader
from deepdta_repro.encoding import CharacterEncoder


def _encoders() -> tuple[CharacterEncoder, CharacterEncoder]:
    smiles = CharacterEncoder("smiles", tuple("CD"), 8).fit(["C", "CC"])
    protein = CharacterEncoder("protein", tuple("ACDEFGHIKLMNPQRSTVWY"), 12).fit(
        ["ACD"]
    )
    return smiles, protein


def test_dataset_shapes_labels_masks_and_indices(
    synthetic_sample_table: pd.DataFrame,
) -> None:
    smiles, protein = _encoders()
    dataset = AffinityDataset(
        synthetic_sample_table, np.asarray([0, 2, 4]), smiles, protein
    )
    item = dataset[1]
    assert item["smiles_ids"].shape == (8,)
    assert item["protein_ids"].shape == (12,)
    assert item["smiles_mask"].dtype == torch.bool
    assert int(item["sample_index"]) == 2
    assert float(item["label"]) == pytest.approx(
        synthetic_sample_table.iloc[2]["pkd"], abs=1e-6
    )
    assert int(item["protein_mask"].sum()) == 3


def test_dataloader_order_is_deterministic(synthetic_sample_table: pd.DataFrame) -> None:
    smiles, protein = _encoders()
    dataset = AffinityDataset(
        synthetic_sample_table, np.arange(len(synthetic_sample_table)), smiles, protein
    )
    first = create_dataloader(dataset, batch_size=7, shuffle=True, seed=123)
    second = create_dataloader(dataset, batch_size=7, shuffle=True, seed=123)
    first_order = np.concatenate([batch["sample_index"].numpy() for batch in first])
    second_order = np.concatenate([batch["sample_index"].numpy() for batch in second])
    np.testing.assert_array_equal(first_order, second_order)
