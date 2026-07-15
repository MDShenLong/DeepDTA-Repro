"""Tiny end-to-end training, checkpoint, and reproducibility smoke tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deepdta_repro.dataset import AffinityDataset, create_dataloader
from deepdta_repro.encoding import CharacterEncoder
from deepdta_repro.models import DeepDTA, DeepDTAConfig
from deepdta_repro.training import (
    TrainingConfig,
    load_checkpoint,
    predict_model,
    train_model,
)


def _model() -> DeepDTA:
    return DeepDTA(
        DeepDTAConfig(
            smiles_vocab_size=8,
            protein_vocab_size=22,
            smiles_embedding_dim=3,
            protein_embedding_dim=3,
            smiles_channels=4,
            protein_channels=4,
            smiles_kernel_sizes=(3, 3),
            protein_kernel_sizes=(3, 3),
            hidden_dims=(8, 4),
            dropout=0.0,
        )
    )


def _loaders(table: pd.DataFrame):
    smiles = CharacterEncoder("smiles", tuple("CD"), 8).fit(["C", "CC"])
    protein = CharacterEncoder("protein", tuple("ACDEFGHIKLMNPQRSTVWY"), 8).fit(
        ["ACD"]
    )
    train = AffinityDataset(table, np.arange(24), smiles, protein)
    validation = AffinityDataset(table, np.arange(24, 30), smiles, protein)
    test = AffinityDataset(table, np.arange(30, 36), smiles, protein)
    return (
        create_dataloader(train, batch_size=8, shuffle=True, seed=9),
        create_dataloader(validation, batch_size=6, shuffle=False, seed=9),
        create_dataloader(test, batch_size=6, shuffle=False, seed=9),
    )


def test_training_checkpoint_and_evaluation_smoke(
    tmp_path: Path, synthetic_sample_table: pd.DataFrame
) -> None:
    torch.manual_seed(9)
    model = _model()
    train, validation, test = _loaders(synthetic_sample_table)
    config = TrainingConfig(
        seed=9,
        batch_size=8,
        learning_rate=0.01,
        max_epochs=2,
        early_stopping_patience=2,
    )
    result = train_model(
        model, train, validation, config, tmp_path / "run", device=torch.device("cpu")
    )
    assert (tmp_path / "run" / "best_checkpoint.pt").exists()
    assert len(result["history"]) == 2
    assert np.isfinite(result["best_validation_loss"])
    truth, predictions, indices = predict_model(model, test, device=torch.device("cpu"))
    assert truth.shape == predictions.shape == indices.shape == (6,)

    restored = _model()
    load_checkpoint(tmp_path / "run" / "best_checkpoint.pt", restored)
    _, restored_predictions, _ = predict_model(
        restored, test, device=torch.device("cpu")
    )
    np.testing.assert_allclose(predictions, restored_predictions, rtol=0, atol=1e-7)


def test_trainer_interface_cannot_receive_test_loader() -> None:
    assert "test_loader" not in inspect.signature(train_model).parameters


def test_same_seed_gives_reproducible_tiny_training(
    tmp_path: Path, synthetic_sample_table: pd.DataFrame
) -> None:
    histories = []
    predictions = []
    for run_number in range(2):
        torch.manual_seed(17)
        model = _model()
        train, validation, test = _loaders(synthetic_sample_table)
        config = TrainingConfig(
            seed=17,
            batch_size=8,
            learning_rate=0.01,
            max_epochs=1,
            early_stopping_patience=1,
        )
        result = train_model(
            model,
            train,
            validation,
            config,
            tmp_path / f"run_{run_number}",
            device=torch.device("cpu"),
        )
        histories.append(result["history"])
        predictions.append(predict_model(model, test, device=torch.device("cpu"))[1])
    assert histories[0] == histories[1]
    np.testing.assert_array_equal(predictions[0], predictions[1])
