"""Pure-PyTorch edge-aware GraphDTA concept model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import yaml

from deepdta_repro.models import SequenceCNN
from deepdta_repro.molecular_graph import MolecularGraphBatch


@dataclass(frozen=True)
class GraphDTAConfig:
    atom_feature_dim: int
    bond_feature_dim: int
    protein_vocab_size: int
    graph_hidden_dim: int = 24
    protein_embedding_dim: int = 12
    protein_channels: int = 12
    protein_kernel_sizes: tuple[int, int] = (5, 7)
    hidden_dims: tuple[int, int] = (96, 48)
    pooling: str = "mean"
    dropout: float = 0.2
    padding_index: int = 0

    def validate(self) -> None:
        integers = (self.atom_feature_dim, self.bond_feature_dim, self.protein_vocab_size,
                    self.graph_hidden_dim, self.protein_embedding_dim, self.protein_channels,
                    *self.protein_kernel_sizes, *self.hidden_dims)
        if any(type(value) is not int or value <= 0 for value in integers):
            raise ValueError("GraphDTA dimensions must be positive integers")
        if self.pooling not in {"mean", "max"} or not 0 <= self.dropout < 1 or self.padding_index != 0:
            raise ValueError("Invalid pooling, dropout, or padding index")


def load_graph_model_config(path: Path, *, atom_feature_dim: int, bond_feature_dim: int,
                            protein_vocab_size: int) -> GraphDTAConfig:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = {"graph_hidden_dim", "protein_embedding_dim", "protein_channels",
                "protein_kernel_sizes", "hidden_dims", "pooling", "dropout", "padding_index"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Invalid GraphDTA config fields in {path}")
    value["protein_kernel_sizes"] = tuple(value["protein_kernel_sizes"])
    value["hidden_dims"] = tuple(value["hidden_dims"])
    config = GraphDTAConfig(atom_feature_dim, bond_feature_dim, protein_vocab_size, **value)
    config.validate()
    return config


class EdgeGraphConv(nn.Module):
    def __init__(self, input_dim: int, edge_dim: int, output_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.neighbor_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.edge_linear = nn.Linear(edge_dim, output_dim, bias=False)

    def forward(self, nodes: torch.Tensor, edge_index: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        output = self.self_linear(nodes)
        if edge_index.shape[1] == 0:
            return output
        source, target = edge_index
        messages = self.neighbor_linear(nodes[source]) + self.edge_linear(edges)
        aggregate = torch.zeros_like(output).index_add_(0, target, messages)
        degree = torch.zeros((len(nodes), 1), dtype=nodes.dtype, device=nodes.device)
        degree.index_add_(0, target, torch.ones((len(target), 1), dtype=nodes.dtype, device=nodes.device))
        return output + aggregate / degree.clamp_min(1)


class GraphDrugEncoder(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, hidden_dim: int, pooling: str) -> None:
        super().__init__()
        self.first = EdgeGraphConv(atom_dim, bond_dim, hidden_dim)
        self.second = EdgeGraphConv(hidden_dim, bond_dim, hidden_dim)
        self.pooling = pooling

    def forward(self, batch: MolecularGraphBatch) -> torch.Tensor:
        nodes = torch.relu(self.first(batch.node_features, batch.edge_index, batch.edge_features))
        nodes = torch.relu(self.second(nodes, batch.edge_index, batch.edge_features))
        if self.pooling == "mean":
            pooled = torch.zeros((batch.graph_count, nodes.shape[1]), device=nodes.device, dtype=nodes.dtype)
            pooled.index_add_(0, batch.graph_index, nodes)
            counts = torch.bincount(batch.graph_index, minlength=batch.graph_count).unsqueeze(1)
            return pooled / counts.clamp_min(1)
        pooled = torch.full((batch.graph_count, nodes.shape[1]), -torch.inf, device=nodes.device, dtype=nodes.dtype)
        return pooled.scatter_reduce(0, batch.graph_index[:, None].expand_as(nodes), nodes, reduce="amax", include_self=True)


class GraphDTA(nn.Module):
    def __init__(self, config: GraphDTAConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.drug_encoder = GraphDrugEncoder(config.atom_feature_dim, config.bond_feature_dim,
                                             config.graph_hidden_dim, config.pooling)
        self.protein_encoder = SequenceCNN(config.protein_vocab_size, config.protein_embedding_dim,
                                           config.protein_channels, config.protein_kernel_sizes,
                                           config.padding_index)
        self.regressor = nn.Sequential(
            nn.Linear(config.graph_hidden_dim + config.protein_channels, config.hidden_dims[0]), nn.ReLU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dims[0], config.hidden_dims[1]), nn.ReLU(),
            nn.Linear(config.hidden_dims[1], 1),
        )

    def forward(self, graph: MolecularGraphBatch, protein_ids: torch.Tensor, protein_mask: torch.Tensor) -> torch.Tensor:
        drug = self.drug_encoder(graph)
        protein = self.protein_encoder(protein_ids, protein_mask)
        return self.regressor(torch.cat([drug, protein], dim=1)).squeeze(1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def configuration(self) -> dict[str, Any]:
        return asdict(self.config)
