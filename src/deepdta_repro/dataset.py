"""Verified frozen-split loading and deterministic PyTorch data pipelines."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from deepdta_repro.data import read_sample_table
from deepdta_repro.data_download import sha256_file
from deepdta_repro.encoding import CharacterEncoder
from deepdta_repro.splitting import read_split_file


@dataclass(frozen=True)
class FrozenSplit:
    """A verified source table and immutable train/validation/test indices."""

    name: str
    fold: int | None
    table: pd.DataFrame
    partitions: Mapping[str, np.ndarray]
    sample_sha256: str
    metadata: Mapping[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def load_frozen_split(project_root: Path, split_name: str, *, fold: int = 0) -> FrozenSplit:
    """Load existing indices only; this function never creates or changes a split."""
    sample_path = project_root / "data" / "processed" / "davis_samples.csv"
    split_directory = project_root / "data" / "splits" / split_name
    metadata_path = split_directory / "metadata.json"
    if not sample_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Prepared samples and frozen split metadata are required")
    sample_hash = sha256_file(sample_path)
    metadata = _load_json(metadata_path)
    if metadata.get("source_sample_sha256") != sample_hash:
        raise ValueError("Frozen split metadata does not match the sample table SHA-256")
    table = read_sample_table(sample_path)
    if split_name == "official_setting1":
        if fold not in range(5):
            raise ValueError("Official setting1 fold must be between 0 and 4")
        filenames = {
            "train": f"fold_{fold}_train.csv",
            "validation": f"fold_{fold}_validation.csv",
            "test": "test.csv",
        }
        fold_value: int | None = fold
    else:
        filenames = {name: f"{name}.csv" for name in ("train", "validation", "test")}
        fold_value = None
    partitions: dict[str, np.ndarray] = {}
    for partition, filename in filenames.items():
        record = metadata.get("files", {}).get(filename)
        if not record:
            raise ValueError(f"Missing metadata for frozen file {filename}")
        path = split_directory / filename
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Frozen split hash mismatch: {path}")
        partitions[partition] = read_split_file(table, path)
    return FrozenSplit(split_name, fold_value, table, partitions, sample_hash, metadata)


class AffinityDataset(Dataset[dict[str, torch.Tensor]]):
    """Tokenized affinity dataset with cached unique drug/protein encodings."""

    def __init__(
        self,
        table: pd.DataFrame,
        indices: np.ndarray,
        smiles_encoder: CharacterEncoder,
        protein_encoder: CharacterEncoder,
        *,
        label_column: str = "pkd",
    ) -> None:
        if label_column not in table:
            raise ValueError(f"Missing label column: {label_column}")
        self.table = table
        self.indices = np.asarray(indices, dtype=np.int64)
        if len(self.indices) == 0:
            raise ValueError("Dataset partition must not be empty")
        if np.any(self.indices < 0) or np.any(self.indices >= len(table)):
            raise ValueError("Dataset contains out-of-range indices")
        self.label_column = label_column
        subset = table.iloc[self.indices]
        self._smiles_cache = {
            value: smiles_encoder.encode(value)
            for value in subset["canonical_smiles"].astype(str).unique()
        }
        self._protein_cache = {
            value: protein_encoder.encode(value)
            for value in subset["protein_sequence"].astype(str).unique()
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        row_index = int(self.indices[item])
        row = self.table.iloc[row_index]
        smiles_ids, smiles_mask = self._smiles_cache[str(row["canonical_smiles"])]
        protein_ids, protein_mask = self._protein_cache[str(row["protein_sequence"])]
        label = float(row[self.label_column])
        if not np.isfinite(label):
            raise ValueError(f"Non-finite label at sample index {row_index}")
        return {
            "smiles_ids": torch.from_numpy(smiles_ids),
            "smiles_mask": torch.from_numpy(smiles_mask),
            "protein_ids": torch.from_numpy(protein_ids),
            "protein_mask": torch.from_numpy(protein_mask),
            "label": torch.tensor(label, dtype=torch.float32),
            "sample_index": torch.tensor(row_index, dtype=torch.int64),
        }


def load_encoders(project_root: Path) -> tuple[CharacterEncoder, CharacterEncoder]:
    encoder_root = project_root / "data" / "processed" / "encoders"
    return (
        CharacterEncoder.load(encoder_root / "smiles.json"),
        CharacterEncoder.load(encoder_root / "protein.json"),
    )


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset: AffinityDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader[dict[str, torch.Tensor]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=_seed_worker if num_workers else None,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def create_partition_loaders(
    frozen: FrozenSplit,
    smiles_encoder: CharacterEncoder,
    protein_encoder: CharacterEncoder,
    *,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
) -> dict[str, DataLoader[dict[str, torch.Tensor]]]:
    return {
        name: create_dataloader(
            AffinityDataset(
                frozen.table, indices, smiles_encoder, protein_encoder, label_column="pkd"
            ),
            batch_size=batch_size,
            shuffle=name == "train",
            seed=seed,
            num_workers=num_workers,
        )
        for name, indices in frozen.partitions.items()
    }
