"""Frozen-split graph affinity datasets with precomputed molecular graphs."""

from __future__ import annotations

import random
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from deepdta_repro.encoding import CharacterEncoder
from deepdta_repro.molecular_graph import MolecularGraph, batch_graphs


class GraphAffinityDataset(Dataset[dict[str, object]]):
    def __init__(self, table: pd.DataFrame, indices: np.ndarray, graphs: Mapping[str, MolecularGraph],
                 protein_encoder: CharacterEncoder) -> None:
        self.table = table
        self.indices = np.asarray(indices, dtype=np.int64)
        if len(self.indices) == 0 or np.any(self.indices < 0) or np.any(self.indices >= len(table)):
            raise ValueError("Invalid graph dataset indices")
        subset = table.iloc[self.indices]
        missing = set(subset.canonical_smiles.astype(str)) - set(graphs)
        if missing:
            raise ValueError(f"Graph cache is missing {len(missing)} molecules")
        self.graphs = graphs
        self.protein_cache = {sequence: protein_encoder.encode(sequence)
                              for sequence in subset.protein_sequence.astype(str).unique()}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, object]:
        index = int(self.indices[item])
        row = self.table.iloc[index]
        protein_ids, protein_mask = self.protein_cache[str(row.protein_sequence)]
        return {"graph": self.graphs[str(row.canonical_smiles)],
                "protein_ids": torch.from_numpy(protein_ids), "protein_mask": torch.from_numpy(protein_mask),
                "label": torch.tensor(float(row.pkd), dtype=torch.float32),
                "sample_index": torch.tensor(index, dtype=torch.int64)}


def collate_graph_affinity(items: list[dict[str, object]]) -> dict[str, object]:
    if not items:
        raise ValueError("Cannot collate an empty graph batch")
    return {"graph": batch_graphs([item["graph"] for item in items]),
            "protein_ids": torch.stack([item["protein_ids"] for item in items]),
            "protein_mask": torch.stack([item["protein_mask"] for item in items]),
            "label": torch.stack([item["label"] for item in items]),
            "sample_index": torch.stack([item["sample_index"] for item in items])}


def _seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)


def create_graph_dataloader(dataset: GraphAffinityDataset, *, batch_size: int, shuffle: bool,
                            seed: int, num_workers: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate_graph_affinity, generator=generator,
                      worker_init_fn=_seed_worker if num_workers else None,
                      persistent_workers=num_workers > 0)
