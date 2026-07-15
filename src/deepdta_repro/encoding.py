"""Deterministic, serializable character encoders for SMILES and proteins."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

# Public fixed character alphabet adapted from the original DeepDTA character
# vocabulary. It is fixed before any split is observed, so token availability
# cannot leak validation/test character frequencies.
SMILES_CHARACTERS = tuple(
    "#%()+-./0123456789:=@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]\\abcdefghijklmnopqrstuvwxyz"
)
PROTEIN_CHARACTERS = tuple("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class CharacterEncoder:
    """Character-level encoder with fixed PAD=0 and UNK=1 semantics."""

    name: str
    characters: tuple[str, ...]
    max_length: int
    padding_side: str = "right"
    truncation_side: str = "right"
    observed_characters: tuple[str, ...] = field(default_factory=tuple)
    fitted: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Encoder name must not be empty")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if self.padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'")
        if self.truncation_side not in {"left", "right"}:
            raise ValueError("truncation_side must be 'left' or 'right'")
        if any(not isinstance(char, str) or len(char) != 1 for char in self.characters):
            raise ValueError("Every vocabulary entry must be one character")
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("Vocabulary characters must be unique")

    @property
    def token_to_id(self) -> dict[str, int]:
        return {PAD_TOKEN: 0, UNK_TOKEN: 1} | {
            character: index + 2 for index, character in enumerate(self.characters)
        }

    @property
    def id_to_token(self) -> dict[int, str]:
        return {index: token for token, index in self.token_to_id.items()}

    @property
    def vocabulary_size(self) -> int:
        return len(self.characters) + 2

    def fit(self, sequences: Iterable[str]) -> "CharacterEncoder":
        """Audit observed characters without changing the fixed vocabulary."""
        observed: set[str] = set()
        found = False
        for sequence in sequences:
            self._validate_sequence(sequence)
            observed.update(sequence)
            found = True
        if not found:
            raise ValueError("Cannot fit an encoder on an empty iterable")
        self.observed_characters = tuple(sorted(observed))
        self.fitted = True
        return self

    @staticmethod
    def _validate_sequence(sequence: str) -> None:
        if not isinstance(sequence, str):
            raise TypeError("Sequences must be strings")
        if not sequence:
            raise ValueError("Sequences must not be empty")

    def encode(self, sequence: str) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        """Encode one sequence to fixed-length token IDs and a non-padding mask."""
        if not self.fitted:
            raise RuntimeError("Encoder must be fitted before encoding")
        self._validate_sequence(sequence)
        if len(sequence) > self.max_length:
            sequence = (
                sequence[: self.max_length]
                if self.truncation_side == "right"
                else sequence[-self.max_length :]
            )
        mapping = self.token_to_id
        encoded = np.asarray([mapping.get(char, 1) for char in sequence], dtype=np.int64)
        ids = np.zeros(self.max_length, dtype=np.int64)
        mask = np.zeros(self.max_length, dtype=np.bool_)
        if self.padding_side == "right":
            ids[: len(encoded)] = encoded
            mask[: len(encoded)] = True
        else:
            ids[-len(encoded) :] = encoded
            mask[-len(encoded) :] = True
        return ids, mask

    def encode_batch(
        self, sequences: Sequence[str]
    ) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        if not sequences:
            raise ValueError("Batch must contain at least one sequence")
        encoded = [self.encode(sequence) for sequence in sequences]
        return np.stack([item[0] for item in encoded]), np.stack([item[1] for item in encoded])

    def decode(self, token_ids: Sequence[int], *, skip_padding: bool = True) -> str:
        """Decode IDs; unknown IDs and UNK are represented by the UNK token."""
        reverse = self.id_to_token
        tokens: list[str] = []
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id == 0 and skip_padding:
                continue
            tokens.append(reverse.get(token_id, UNK_TOKEN))
        return "".join(tokens)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "name": self.name,
            "characters": list(self.characters),
            "max_length": self.max_length,
            "padding_side": self.padding_side,
            "truncation_side": self.truncation_side,
            "observed_characters": list(self.observed_characters),
            "fitted": self.fitted,
            "pad_token": PAD_TOKEN,
            "pad_index": 0,
            "unk_token": UNK_TOKEN,
            "unk_index": 1,
            "vocabulary_source": "fixed public audited character table",
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: Path) -> "CharacterEncoder":
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        required = {
            "name",
            "characters",
            "max_length",
            "padding_side",
            "truncation_side",
            "observed_characters",
            "fitted",
        }
        missing = required - set(value)
        if missing:
            raise ValueError(f"Encoder file is missing fields: {sorted(missing)}")
        return cls(
            name=value["name"],
            characters=tuple(value["characters"]),
            max_length=value["max_length"],
            padding_side=value["padding_side"],
            truncation_side=value["truncation_side"],
            observed_characters=tuple(value["observed_characters"]),
            fitted=value["fitted"],
        )


def create_smiles_encoder(max_length: int = 100) -> CharacterEncoder:
    return CharacterEncoder("smiles", SMILES_CHARACTERS, max_length)


def create_protein_encoder(max_length: int = 1500) -> CharacterEncoder:
    return CharacterEncoder("protein", PROTEIN_CHARACTERS, max_length)
