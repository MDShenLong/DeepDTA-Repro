"""Tests for stable sample expansion and protein sequence grouping."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from deepdta_repro.data import (
    build_davis_sample_table,
    build_protein_sequence_groups,
)
from deepdta_repro.data_download import sha256_file


def _write_raw_fixture(path: Path) -> dict[str, str]:
    path.mkdir(parents=True)
    (path / "ligands_can.txt").write_text(
        json.dumps({"D0": "CC", "D1": "CO"}), encoding="utf-8"
    )
    (path / "proteins.txt").write_text(
        json.dumps({"P0": "ACD", "P1": "ACD"}), encoding="utf-8"
    )
    (path / "Y").write_bytes(
        pickle.dumps(np.asarray([[1.0, np.nan], [10.0, 100.0]]), protocol=2)
    )
    return {item.name: sha256_file(item) for item in path.iterdir()}


def test_sample_table_preserves_valid_position_order_and_raw_files(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    before = _write_raw_fixture(raw)
    table = build_davis_sample_table(raw)
    after = {item.name: sha256_file(item) for item in raw.iterdir()}
    assert before == after
    assert table["valid_pair_index"].tolist() == [0, 1, 2]
    assert table["matrix_row_index"].tolist() == [0, 1, 1]
    assert table["matrix_col_index"].tolist() == [0, 0, 1]
    np.testing.assert_allclose(table["pkd"], [9.0, 8.0, 7.0])
    assert table["sample_id"].is_unique


def test_identical_protein_sequences_share_stable_group(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_raw_fixture(raw)
    table = build_davis_sample_table(raw)
    groups = build_protein_sequence_groups(table)
    assert groups["protein_sequence_group_id"].nunique() == 1
    assert groups["protein_sequence_hash"].nunique() == 1
    assert groups["group_size"].tolist() == [2, 2]
