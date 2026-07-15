"""Interpretable molecular and protein features for traditional baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class FeatureConfig:
    morgan_radius: int = 2
    morgan_bits: int = 512

    @property
    def feature_dimension(self) -> int:
        return self.morgan_bits + len(AMINO_ACIDS) + 1


def morgan_fingerprint(
    smiles: str, *, radius: int = 2, n_bits: int = 512
) -> NDArray[np.float32]:
    """Return a fixed-size Morgan bit fingerprint or reject invalid SMILES."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit cannot parse SMILES: {smiles!r}")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fingerprint = generator.GetFingerprint(molecule)
    output = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, output)
    return output


def protein_composition(sequence: str) -> NDArray[np.float32]:
    """Return 20 amino-acid fractions plus log1p full sequence length."""
    if not sequence:
        raise ValueError("Protein sequence must not be empty")
    length = len(sequence)
    counts = np.asarray([sequence.count(amino_acid) for amino_acid in AMINO_ACIDS])
    composition = counts.astype(np.float32) / float(length)
    return np.concatenate(
        [composition, np.asarray([np.log1p(length)], dtype=np.float32)]
    )


def build_feature_matrix(
    table: pd.DataFrame, config: FeatureConfig = FeatureConfig()
) -> NDArray[np.float32]:
    """Build cached Morgan + protein-composition features in table row order."""
    required = {"canonical_smiles", "protein_sequence"}
    if not required <= set(table.columns):
        raise ValueError(f"Feature table is missing columns: {sorted(required - set(table.columns))}")
    smiles_values = table["canonical_smiles"].astype(str)
    protein_values = table["protein_sequence"].astype(str)
    drug_cache = {
        value: morgan_fingerprint(
            value, radius=config.morgan_radius, n_bits=config.morgan_bits
        )
        for value in smiles_values.unique()
    }
    protein_cache = {value: protein_composition(value) for value in protein_values.unique()}
    features = np.empty((len(table), config.feature_dimension), dtype=np.float32)
    for index, (smiles, protein) in enumerate(
        zip(smiles_values, protein_values, strict=True)
    ):
        features[index, : config.morgan_bits] = drug_cache[smiles]
        features[index, config.morgan_bits :] = protein_cache[protein]
    if not np.all(np.isfinite(features)):
        raise ValueError("Traditional features contain NaN or infinite values")
    return features
