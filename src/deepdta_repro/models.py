"""Compact, configurable PyTorch implementation of the core DeepDTA idea."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import yaml


@dataclass(frozen=True)
class DeepDTAConfig:
    smiles_vocab_size: int
    protein_vocab_size: int
    smiles_embedding_dim: int
    protein_embedding_dim: int
    smiles_channels: int
    protein_channels: int
    smiles_kernel_sizes: tuple[int, int]
    protein_kernel_sizes: tuple[int, int]
    hidden_dims: tuple[int, int]
    dropout: float
    padding_index: int = 0

    def validate(self) -> None:
        integer_fields = (
            self.smiles_vocab_size,
            self.protein_vocab_size,
            self.smiles_embedding_dim,
            self.protein_embedding_dim,
            self.smiles_channels,
            self.protein_channels,
            *self.smiles_kernel_sizes,
            *self.protein_kernel_sizes,
            *self.hidden_dims,
        )
        if any(type(value) is not int or value <= 0 for value in integer_fields):
            raise ValueError("All vocabulary, embedding, channel, kernel, and hidden sizes must be positive integers")
        if any(kernel % 2 == 0 for kernel in (*self.smiles_kernel_sizes, *self.protein_kernel_sizes)):
            raise ValueError("Kernel sizes must be odd so masks retain the input length")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.padding_index != 0:
            raise ValueError("This project requires PAD index 0")


def load_model_config(
    path: Path, *, smiles_vocab_size: int, protein_vocab_size: int
) -> DeepDTAConfig:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Model config must be a YAML mapping: {path}")
    expected = {
        "smiles_embedding_dim",
        "protein_embedding_dim",
        "smiles_channels",
        "protein_channels",
        "smiles_kernel_sizes",
        "protein_kernel_sizes",
        "hidden_dims",
        "dropout",
        "padding_index",
    }
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown or missing:
        raise ValueError(f"Invalid model config fields; missing={sorted(missing)}, unknown={sorted(unknown)}")
    for key in ("smiles_kernel_sizes", "protein_kernel_sizes", "hidden_dims"):
        if not isinstance(value[key], list) or len(value[key]) != 2:
            raise ValueError(f"{key} must contain exactly two integers")
        value[key] = tuple(value[key])
    config = DeepDTAConfig(
        smiles_vocab_size=smiles_vocab_size,
        protein_vocab_size=protein_vocab_size,
        **value,
    )
    config.validate()
    return config


class SequenceCNN(nn.Module):
    """Embedding, two same-length Conv1d blocks, and masked global max pooling."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int,
        channels: int,
        kernel_sizes: tuple[int, int],
        padding_index: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dim, padding_idx=padding_index
        )
        self.convolutions = nn.Sequential(
            nn.Conv1d(
                embedding_dim,
                channels,
                kernel_sizes[0],
                padding=kernel_sizes[0] // 2,
            ),
            nn.ReLU(),
            nn.Conv1d(
                channels,
                channels,
                kernel_sizes[1],
                padding=kernel_sizes[1] // 2,
            ),
            nn.ReLU(),
        )

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2 or mask.shape != token_ids.shape:
            raise ValueError("token_ids and mask must have matching [batch, length] shapes")
        if not torch.all(mask.any(dim=1)):
            raise ValueError("Every sequence must contain at least one non-padding token")
        embedded = self.embedding(token_ids).transpose(1, 2)
        features = self.convolutions(embedded)
        features = features.masked_fill(~mask.unsqueeze(1).bool(), -torch.inf)
        return torch.amax(features, dim=2)


class DeepDTA(nn.Module):
    """Two character-CNN branches followed by an MLP pKd regressor."""

    def __init__(self, config: DeepDTAConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.smiles_encoder = SequenceCNN(
            config.smiles_vocab_size,
            config.smiles_embedding_dim,
            config.smiles_channels,
            config.smiles_kernel_sizes,
            config.padding_index,
        )
        self.protein_encoder = SequenceCNN(
            config.protein_vocab_size,
            config.protein_embedding_dim,
            config.protein_channels,
            config.protein_kernel_sizes,
            config.padding_index,
        )
        self.regressor = nn.Sequential(
            nn.Linear(
                config.smiles_channels + config.protein_channels,
                config.hidden_dims[0],
            ),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dims[0], config.hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(config.hidden_dims[1], 1),
        )

    def forward(
        self,
        smiles_ids: torch.Tensor,
        smiles_mask: torch.Tensor,
        protein_ids: torch.Tensor,
        protein_mask: torch.Tensor,
    ) -> torch.Tensor:
        drug_vector = self.smiles_encoder(smiles_ids, smiles_mask)
        protein_vector = self.protein_encoder(protein_ids, protein_mask)
        fused = torch.cat([drug_vector, protein_vector], dim=1)
        return self.regressor(fused).squeeze(1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def configuration(self) -> dict[str, Any]:
        return asdict(self.config)
