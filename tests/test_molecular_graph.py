from __future__ import annotations

import torch
import pytest

from deepdta_repro.graph_models import GraphDTA, GraphDTAConfig
from deepdta_repro.molecular_graph import (
    ATOM_FEATURE_DIM, BOND_FEATURE_DIM, batch_graphs, load_graph_cache,
    save_graph_cache, scaffold_id, smiles_to_graph,
)


def test_smiles_graph_is_deterministic_and_shaped() -> None:
    first, second = smiles_to_graph("CCO"), smiles_to_graph("CCO")
    assert first.node_features.shape == (3, ATOM_FEATURE_DIM)
    assert first.edge_index.shape == (2, 4)
    assert first.edge_features.shape == (4, BOND_FEATURE_DIM)
    assert torch.equal(first.node_features, second.node_features)
    assert torch.equal(first.edge_index, second.edge_index)


@pytest.mark.parametrize("smiles", ["", "not-a-smiles"])
def test_invalid_smiles_is_rejected(smiles: str) -> None:
    with pytest.raises(ValueError):
        smiles_to_graph(smiles)


def test_graph_batch_and_graphdta_forward() -> None:
    batch = batch_graphs([smiles_to_graph("CCO"), smiles_to_graph("c1ccccc1")])
    assert batch.graph_count == 2 and batch.graph_index.max() == 1
    model = GraphDTA(GraphDTAConfig(ATOM_FEATURE_DIM, BOND_FEATURE_DIM, 22))
    protein = torch.randint(1, 22, (2, 40))
    prediction = model(batch, protein, torch.ones_like(protein, dtype=torch.bool))
    assert prediction.shape == (2,) and torch.isfinite(prediction).all()


def test_graph_cache_round_trip(tmp_path) -> None:
    path = tmp_path / "graphs.pt"
    graph = smiles_to_graph("CCO")
    source_hash = "a" * 64
    save_graph_cache(path, {"CCO": graph}, source_sample_sha256=source_hash)
    loaded, metadata = load_graph_cache(path, source_sample_sha256=source_hash)
    assert torch.equal(loaded["CCO"].node_features, graph.node_features)
    assert metadata["graph_count"] == 1


def test_scaffold_extraction_and_acyclic_policy() -> None:
    assert scaffold_id("c1ccccc1O").startswith("murcko:")
    assert scaffold_id("CCO").startswith("acyclic_singleton:")
    assert scaffold_id("CCO") == scaffold_id("OCC")
