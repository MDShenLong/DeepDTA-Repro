"""Shape and padding-mask tests for the compact DeepDTA network."""

from __future__ import annotations

import torch

from deepdta_repro.models import DeepDTA, DeepDTAConfig


def small_config() -> DeepDTAConfig:
    return DeepDTAConfig(
        smiles_vocab_size=12,
        protein_vocab_size=22,
        smiles_embedding_dim=4,
        protein_embedding_dim=4,
        smiles_channels=5,
        protein_channels=6,
        smiles_kernel_sizes=(3, 3),
        protein_kernel_sizes=(3, 3),
        hidden_dims=(8, 4),
        dropout=0.0,
    )


def test_model_output_shape_and_parameter_count() -> None:
    model = DeepDTA(small_config())
    smiles = torch.tensor([[2, 3, 0, 0], [2, 4, 5, 0]])
    protein = torch.tensor([[2, 3, 4, 0, 0], [4, 5, 6, 7, 0]])
    output = model(smiles, smiles.ne(0), protein, protein.ne(0))
    assert output.shape == (2,)
    assert model.parameter_count > 0
    assert torch.all(torch.isfinite(output))


def test_padding_embedding_is_fixed_zero() -> None:
    model = DeepDTA(small_config())
    assert torch.count_nonzero(model.smiles_encoder.embedding.weight[0]) == 0
    assert torch.count_nonzero(model.protein_encoder.embedding.weight[0]) == 0
