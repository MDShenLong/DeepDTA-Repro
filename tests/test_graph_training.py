from __future__ import annotations

import pandas as pd
import torch

from deepdta_repro.encoding import create_protein_encoder
from deepdta_repro.graph_dataset import GraphAffinityDataset, create_graph_dataloader
from deepdta_repro.graph_models import GraphDTA, GraphDTAConfig
from deepdta_repro.graph_training import GraphTrainingConfig, load_graph_checkpoint, train_graph_model
from deepdta_repro.molecular_graph import ATOM_FEATURE_DIM, BOND_FEATURE_DIM, smiles_to_graph


def test_graphdta_smoke_training_and_checkpoint(tmp_path) -> None:
    table = pd.DataFrame({"canonical_smiles": ["CCO", "CCN"] * 12,
                          "protein_sequence": ["ACDEFG"] * 24,
                          "pkd": [5.0, 7.0] * 12})
    encoder = create_protein_encoder(20).fit(table.protein_sequence)
    graphs = {value: smiles_to_graph(value) for value in table.canonical_smiles.unique()}
    train = GraphAffinityDataset(table, torch.arange(16).numpy(), graphs, encoder)
    validation = GraphAffinityDataset(table, torch.arange(16, 24).numpy(), graphs, encoder)
    train_loader = create_graph_dataloader(train, batch_size=8, shuffle=True, seed=3)
    validation_loader = create_graph_dataloader(validation, batch_size=8, shuffle=False, seed=3)
    config = GraphDTAConfig(ATOM_FEATURE_DIM, BOND_FEATURE_DIM, encoder.vocabulary_size,
                            graph_hidden_dim=8, protein_embedding_dim=4, protein_channels=4,
                            hidden_dims=(12, 6))
    model = GraphDTA(config)
    result = train_graph_model(model, train_loader, validation_loader,
                               GraphTrainingConfig(seed=3, batch_size=8, learning_rate=0.01,
                                                   max_epochs=3, early_stopping_patience=3),
                               tmp_path, device=torch.device("cpu"))
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    restored = GraphDTA(config)
    checkpoint = load_graph_checkpoint(tmp_path / "best_checkpoint.pt", restored)
    assert checkpoint["best_epoch"] >= 1
