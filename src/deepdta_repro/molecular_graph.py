"""Deterministic RDKit molecular graphs and compact graph batching utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

ATOM_ELEMENTS = (5, 6, 7, 8, 9, 15, 16, 17, 35, 53)
ATOM_FEATURE_DIM = 41
BOND_FEATURE_DIM = 10


@dataclass(frozen=True)
class GraphFeatureConfig:
    element_categories: tuple[int, ...] = ATOM_ELEMENTS
    degree_max: int = 5
    formal_charge_min: int = -2
    formal_charge_max: int = 2
    total_hydrogen_max: int = 4
    include_chirality: bool = True


@dataclass(frozen=True)
class MolecularGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    canonical_smiles: str

    @property
    def atom_count(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def bond_count(self) -> int:
        return int(self.edge_index.shape[1] // 2)


@dataclass(frozen=True)
class MolecularGraphBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    graph_index: torch.Tensor
    graph_count: int

    def to(self, device: torch.device | str) -> "MolecularGraphBatch":
        return MolecularGraphBatch(
            self.node_features.to(device), self.edge_index.to(device),
            self.edge_features.to(device), self.graph_index.to(device), self.graph_count
        )


def _one_hot(value: object, categories: Sequence[object], *, unknown: bool = True) -> list[float]:
    size = len(categories) + int(unknown)
    result = [0.0] * size
    try:
        result[categories.index(value)] = 1.0
    except ValueError:
        if not unknown:
            raise
        result[-1] = 1.0
    return result


def atom_features(atom: Chem.Atom) -> np.ndarray:
    hybridizations = (
        Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
        Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2,
    )
    chiralities = (Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                   Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    degree = min(atom.GetDegree(), 6)
    charge = int(np.clip(atom.GetFormalCharge(), -2, 2))
    hydrogens = min(atom.GetTotalNumHs(), 5)
    values = (
        _one_hot(atom.GetAtomicNum(), list(ATOM_ELEMENTS))
        + _one_hot(degree, list(range(6)))
        + _one_hot(charge, list(range(-2, 3)), unknown=False)
        + _one_hot(atom.GetHybridization(), list(hybridizations))
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        + _one_hot(hydrogens, list(range(5)))
        + _one_hot(atom.GetChiralTag(), list(chiralities))
    )
    output = np.asarray(values, dtype=np.float32)
    if output.shape != (ATOM_FEATURE_DIM,):
        raise RuntimeError(f"Unexpected atom feature shape: {output.shape}")
    return output


def bond_features(bond: Chem.Bond) -> np.ndarray:
    bond_types = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
    stereos = (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE)
    values = (_one_hot(bond.GetBondType(), list(bond_types), unknown=False)
              + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
              + _one_hot(bond.GetStereo(), list(stereos)))
    output = np.asarray(values, dtype=np.float32)
    if output.shape != (BOND_FEATURE_DIM,):
        raise RuntimeError(f"Unexpected bond feature shape: {output.shape}")
    return output


def smiles_to_graph(smiles: str) -> MolecularGraph:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")
    molecule = Chem.MolFromSmiles(smiles, sanitize=True)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"RDKit could not create a valid non-empty molecule: {smiles!r}")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    nodes = np.stack([atom_features(atom) for atom in molecule.GetAtoms()])
    edges: list[tuple[int, int]] = []
    attributes: list[np.ndarray] = []
    for bond in molecule.GetBonds():
        source, target = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = bond_features(bond)
        edges.extend([(source, target), (target, source)])
        attributes.extend([feature, feature])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.int64).T.contiguous()
        edge_attributes = torch.from_numpy(np.stack(attributes))
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int64)
        edge_attributes = torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32)
    return MolecularGraph(torch.from_numpy(nodes), edge_index, edge_attributes, canonical)


def batch_graphs(graphs: Sequence[MolecularGraph]) -> MolecularGraphBatch:
    if not graphs:
        raise ValueError("At least one molecular graph is required")
    node_parts, edge_parts, edge_features, graph_indices = [], [], [], []
    offset = 0
    for graph_number, graph in enumerate(graphs):
        node_parts.append(graph.node_features)
        edge_parts.append(graph.edge_index + offset)
        edge_features.append(graph.edge_features)
        graph_indices.append(torch.full((graph.atom_count,), graph_number, dtype=torch.int64))
        offset += graph.atom_count
    return MolecularGraphBatch(torch.cat(node_parts), torch.cat(edge_parts, dim=1),
                               torch.cat(edge_features), torch.cat(graph_indices), len(graphs))


def scaffold_id(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles, sanitize=True)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Cannot extract scaffold from invalid SMILES: {smiles!r}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=True)
    if scaffold:
        return f"murcko:{scaffold}"
    digest = hashlib.sha256(Chem.MolToSmiles(molecule, canonical=True).encode("utf-8")).hexdigest()[:16]
    return f"acyclic_singleton:{digest}"


def save_graph_cache(path: Path, graphs: Mapping[str, MolecularGraph], *, source_sample_sha256: str) -> None:
    if len(source_sample_sha256) != 64:
        raise ValueError("source_sample_sha256 must be a SHA-256")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema_version": 1, "source_sample_sha256": source_sample_sha256,
                "rdkit_version": rdBase.rdkitVersion, "feature_config": asdict(GraphFeatureConfig()),
                "atom_feature_dim": ATOM_FEATURE_DIM, "bond_feature_dim": BOND_FEATURE_DIM,
                "graph_count": len(graphs)}
    torch.save({"metadata": metadata, "graphs": dict(graphs)}, path)


def load_graph_cache(path: Path, *, source_sample_sha256: str) -> tuple[dict[str, MolecularGraph], dict[str, object]]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    metadata = value.get("metadata", {})
    if metadata.get("source_sample_sha256") != source_sample_sha256:
        raise ValueError("Graph cache source sample SHA-256 mismatch")
    if metadata.get("atom_feature_dim") != ATOM_FEATURE_DIM or metadata.get("bond_feature_dim") != BOND_FEATURE_DIM:
        raise ValueError("Graph cache feature schema mismatch")
    graphs = value.get("graphs")
    if not isinstance(graphs, dict) or len(graphs) != metadata.get("graph_count"):
        raise ValueError("Malformed graph cache")
    return graphs, metadata

