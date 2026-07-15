"""Tests for encoder/config/split serialization and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepdta_repro.encoding import CharacterEncoder
from deepdta_repro.prepare import load_base_config
from deepdta_repro.splitting import read_split_file, write_split_file


def test_encoder_save_load_round_trip(tmp_path: Path) -> None:
    encoder = CharacterEncoder("serial", tuple("ABC"), 5).fit(["ABC"])
    path = tmp_path / "encoder.json"
    encoder.save(path)
    loaded = CharacterEncoder.load(path)
    original_ids, original_mask = encoder.encode("ACZ")
    loaded_ids, loaded_mask = loaded.encode("ACZ")
    np.testing.assert_array_equal(original_ids, loaded_ids)
    np.testing.assert_array_equal(original_mask, loaded_mask)
    assert encoder.to_dict() == loaded.to_dict()


def test_config_rejects_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "seed: 1\nlabel_column: pkd\nsmiles_max_length: 100\n"
        "protein_max_length: 1500\npadding_side: right\n"
        "truncation_side: right\nsource_sample_sha256: null\n"
        "unexpected: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown configuration"):
        load_base_config(path)


def test_split_file_round_trip(
    tmp_path: Path, synthetic_sample_table: pd.DataFrame
) -> None:
    expected = np.asarray([1, 3, 5], dtype=np.int64)
    path = tmp_path / "split.csv"
    write_split_file(synthetic_sample_table, expected, path)
    actual = read_split_file(synthetic_sample_table, path)
    np.testing.assert_array_equal(actual, expected)
