"""Unit tests for Davis structure parsing, folds, and affinity conversion."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from deepdta_repro.davis_audit import (
    DataFormatError,
    kd_nm_to_pkd,
    load_affinity_matrix,
    load_json_dictionary,
    validate_folds,
)


def test_load_json_dictionary_preserves_order(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.json"
    path.write_text('{"drug_b": "CCC", "drug_a": "CO"}', encoding="utf-8")
    parsed = load_json_dictionary(path)
    assert list(parsed) == ["drug_b", "drug_a"]
    assert list(parsed.values()) == ["CCC", "CO"]


def test_load_json_dictionary_rejects_non_dictionary(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('["CCC"]', encoding="utf-8")
    with pytest.raises(DataFormatError, match="JSON object"):
        load_json_dictionary(path)


def test_load_affinity_matrix_with_nan(tmp_path: Path) -> None:
    expected = np.asarray([[1.0, np.nan], [10.0, 100.0]], dtype=np.float64)
    path = tmp_path / "Y"
    path.write_bytes(pickle.dumps(expected, protocol=2))
    actual = load_affinity_matrix(path)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_pkd_conversion_known_values() -> None:
    actual = kd_nm_to_pkd([1.0, 10.0, 1_000.0, 1_000_000_000.0])
    np.testing.assert_allclose(actual, [9.0, 8.0, 6.0, 0.0])


@pytest.mark.parametrize("invalid", [[0.0], [-1.0], [np.inf]])
def test_pkd_conversion_rejects_invalid_values(invalid: list[float]) -> None:
    with pytest.raises(ValueError):
        kd_nm_to_pkd(invalid)


def test_pkd_conversion_handles_missing_values_explicitly() -> None:
    with pytest.raises(ValueError, match="missing"):
        kd_nm_to_pkd([1.0, np.nan])
    converted = kd_nm_to_pkd([1.0, np.nan], allow_nan=True)
    assert converted[0] == pytest.approx(9.0)
    assert np.isnan(converted[1])


def test_validate_folds_accepts_disjoint_complete_partition() -> None:
    train = [[0], [1], [2], [3], [4]]
    summary = validate_folds(train, [5, 6], valid_count=7)
    assert summary["train_union_size"] == 5
    assert summary["test_size"] == 2
    assert summary["covers_all_valid_samples"] is True


def test_validate_folds_rejects_out_of_range_index() -> None:
    with pytest.raises(DataFormatError, match="out-of-range"):
        validate_folds([[0], [1], [2], [3], [7]], [4, 5], valid_count=7)


def test_validate_folds_rejects_train_test_overlap() -> None:
    with pytest.raises(DataFormatError, match="overlap"):
        validate_folds([[0], [1], [2], [3], [4]], [4, 5], valid_count=6)


def test_validate_folds_rejects_duplicate_training_indices() -> None:
    with pytest.raises(DataFormatError, match="overlap"):
        validate_folds([[0], [1], [2], [3], [3]], [4], valid_count=5)
