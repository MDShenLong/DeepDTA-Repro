"""Bemis-Murcko scaffold grouping and leakage audit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from deepdta_repro.molecular_graph import scaffold_id
from deepdta_repro.splitting import grouped_split_indices


def attach_scaffolds(table: pd.DataFrame) -> pd.DataFrame:
    required = {"drug_id", "canonical_smiles", "valid_pair_index"}
    if not required <= set(table):
        raise ValueError(f"Missing scaffold fields: {sorted(required - set(table))}")
    result = table.copy()
    drug_smiles = result[["drug_id", "canonical_smiles"]].drop_duplicates()
    if drug_smiles.drug_id.duplicated().any():
        raise ValueError("A drug ID maps to multiple SMILES strings")
    mapping = {row.drug_id: scaffold_id(row.canonical_smiles) for row in drug_smiles.itertuples()}
    result["scaffold_id"] = result.drug_id.map(mapping)
    if result.scaffold_id.isna().any():
        raise ValueError("Failed to assign every scaffold")
    return result


def create_scaffold_partitions(table: pd.DataFrame, *, seed: int = 2025,
                               candidate_searches: int = 5000) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    enriched = attach_scaffolds(table)
    partitions = grouped_split_indices(enriched, "scaffold_id", seed=seed,
                                       candidate_searches=candidate_searches)
    return enriched, partitions


def audit_scaffold_partitions(table: pd.DataFrame, partitions: dict[str, np.ndarray]) -> dict[str, object]:
    expected = {"train", "validation", "test"}
    if set(partitions) != expected:
        raise ValueError("Scaffold partitions must contain train/validation/test")
    sets = {name: set(map(int, values)) for name, values in partitions.items()}
    if any(sets[a] & sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Scaffold partitions overlap by sample")
    if set.union(*sets.values()) != set(range(len(table))):
        raise ValueError("Scaffold partitions do not cover the sample table")
    scaffold_sets = {name: set(table.iloc[list(values)].scaffold_id) for name, values in sets.items()}
    drug_sets = {name: set(table.iloc[list(values)].drug_id) for name, values in sets.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if scaffold_sets[a] & scaffold_sets[b]:
            raise ValueError("Scaffold leakage detected")
        if drug_sets[a] & drug_sets[b]:
            raise ValueError("Drug leakage detected")
    return {
        "sample_counts": {name: len(values) for name, values in sets.items()},
        "drug_counts": {name: len(drug_sets[name]) for name in expected},
        "scaffold_counts": {name: len(scaffold_sets[name]) for name in expected},
        "sample_overlap": 0, "drug_overlap": 0, "scaffold_overlap": 0,
        "complete_coverage": True,
    }

