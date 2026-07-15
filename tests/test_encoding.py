"""Tests for independent character encoders, masks, and truncation."""

from __future__ import annotations

import numpy as np
import pytest

from deepdta_repro.encoding import CharacterEncoder


def test_encoder_padding_unknown_and_mask() -> None:
    encoder = CharacterEncoder("test", tuple("ABC"), max_length=5).fit(["AB"])
    ids, mask = encoder.encode("ABZ")
    assert ids.tolist() == [2, 3, 1, 0, 0]
    assert mask.tolist() == [True, True, True, False, False]
    assert encoder.decode(ids) == "AB<UNK>"


def test_encoder_right_and_left_truncation() -> None:
    right = CharacterEncoder("right", tuple("ABCDE"), 3).fit(["ABCDE"])
    left = CharacterEncoder(
        "left", tuple("ABCDE"), 3, truncation_side="left"
    ).fit(["ABCDE"])
    assert right.decode(right.encode("ABCDE")[0]) == "ABC"
    assert left.decode(left.encode("ABCDE")[0]) == "CDE"


def test_encoder_batch_is_deterministic() -> None:
    encoder = CharacterEncoder("batch", tuple("AB"), 3).fit(["A", "AB"])
    first_ids, first_mask = encoder.encode_batch(["A", "AB"])
    second_ids, second_mask = encoder.encode_batch(["A", "AB"])
    np.testing.assert_array_equal(first_ids, second_ids)
    np.testing.assert_array_equal(first_mask, second_mask)
    assert first_ids.shape == (2, 3)


def test_encoder_rejects_invalid_input() -> None:
    encoder = CharacterEncoder("test", tuple("AB"), 3).fit(["A"])
    with pytest.raises(TypeError):
        encoder.encode(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        encoder.encode("")
