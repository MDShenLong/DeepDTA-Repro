"""Stable Davis sample-table construction and serialization."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from deepdta_repro.data_download import sha256_file
from deepdta_repro.davis_audit import kd_nm_to_pkd, load_affinity_matrix, load_json_dictionary

SAMPLE_COLUMNS: Final[tuple[str, ...]] = (
    "sample_id",
    "matrix_row_index",
    "matrix_col_index",
    "valid_pair_index",
    "drug_id",
    "protein_id",
    "canonical_smiles",
    "protein_sequence",
    "protein_sequence_hash",
    "protein_sequence_group_id",
    "kd_nm",
    "pkd",
)


def stable_sha256(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def protein_sequence_identity(sequence: str) -> tuple[str, str]:
    """Return stable full-sequence hash and group ID independent of input order."""
    digest = stable_sha256(sequence)
    return digest, f"protein_sequence_sha256:{digest}"


def stable_sample_id(
    drug_id: str, protein_id: str, matrix_row_index: int, matrix_col_index: int
) -> str:
    """Build a stable ID from source identities and explicit matrix coordinates."""
    identity = (
        f"drug={drug_id}\x1fprotein={protein_id}\x1f"
        f"row={matrix_row_index}\x1fcolumn={matrix_col_index}"
    )
    return f"davis_sample_sha256:{stable_sha256(identity)}"


def build_davis_sample_table(raw_directory: Path) -> pd.DataFrame:
    """Expand valid matrix positions in the exact order used by official folds."""
    ligands = load_json_dictionary(raw_directory / "ligands_can.txt")
    proteins = load_json_dictionary(raw_directory / "proteins.txt")
    matrix = load_affinity_matrix(raw_directory / "Y")
    if matrix.shape != (len(ligands), len(proteins)):
        raise ValueError("Affinity matrix axes do not match ligand/protein dictionaries")

    drug_ids = list(ligands)
    protein_ids = list(proteins)
    rows, columns = np.where(~np.isnan(matrix))
    kd_values = matrix[rows, columns]
    pkd_values = kd_nm_to_pkd(kd_values)
    records: list[dict[str, object]] = []
    sequence_identities = {
        protein_id: protein_sequence_identity(sequence)
        for protein_id, sequence in proteins.items()
    }
    for valid_index, (row, column, kd, pkd) in enumerate(
        zip(rows, columns, kd_values, pkd_values, strict=True)
    ):
        drug_id = drug_ids[int(row)]
        protein_id = protein_ids[int(column)]
        sequence_hash, group_id = sequence_identities[protein_id]
        records.append(
            {
                "sample_id": stable_sample_id(drug_id, protein_id, int(row), int(column)),
                "matrix_row_index": int(row),
                "matrix_col_index": int(column),
                "valid_pair_index": valid_index,
                "drug_id": drug_id,
                "protein_id": protein_id,
                "canonical_smiles": ligands[drug_id],
                "protein_sequence": proteins[protein_id],
                "protein_sequence_hash": sequence_hash,
                "protein_sequence_group_id": group_id,
                "kd_nm": float(kd),
                "pkd": float(pkd),
            }
        )
    table = pd.DataFrame.from_records(records, columns=SAMPLE_COLUMNS)
    validate_sample_table(table, matrix)
    return table


def validate_sample_table(table: pd.DataFrame, source_matrix: np.ndarray | None = None) -> None:
    """Validate stable IDs, valid-pair order, and single pKd conversion."""
    missing_columns = set(SAMPLE_COLUMNS) - set(table.columns)
    if missing_columns:
        raise ValueError(f"Sample table is missing columns: {sorted(missing_columns)}")
    if table.empty:
        raise ValueError("Sample table must not be empty")
    if table["sample_id"].duplicated().any():
        raise ValueError("sample_id values must be unique")
    expected_indices = np.arange(len(table), dtype=np.int64)
    if not np.array_equal(table["valid_pair_index"].to_numpy(), expected_indices):
        raise ValueError("valid_pair_index must be contiguous and preserve np.where order")
    recalculated = kd_nm_to_pkd(table["kd_nm"].to_numpy())
    if not np.allclose(recalculated, table["pkd"].to_numpy(), rtol=0.0, atol=1e-12):
        raise ValueError("pKd values do not match one conversion from Kd in nM")
    if source_matrix is not None:
        rows, columns = np.where(~np.isnan(source_matrix))
        if len(rows) != len(table):
            raise ValueError("Sample count differs from source valid-pair count")
        if not np.array_equal(rows, table["matrix_row_index"].to_numpy()):
            raise ValueError("matrix_row_index differs from np.where valid order")
        if not np.array_equal(columns, table["matrix_col_index"].to_numpy()):
            raise ValueError("matrix_col_index differs from np.where valid order")
        observed = source_matrix[rows, columns]
        if not np.array_equal(observed, table["kd_nm"].to_numpy()):
            raise ValueError("Kd values differ from source matrix")


def build_protein_sequence_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Create one stable sequence-group record per source protein ID."""
    proteins = table[
        ["protein_id", "protein_sequence", "protein_sequence_hash", "protein_sequence_group_id"]
    ].drop_duplicates()
    if proteins["protein_id"].duplicated().any():
        raise ValueError("A protein ID maps to more than one sequence")
    group_sizes = proteins.groupby("protein_sequence_group_id")["protein_id"].transform("size")
    result = proteins.assign(
        sequence_length=proteins["protein_sequence"].str.len(), group_size=group_sizes
    )[
        [
            "protein_id",
            "protein_sequence_hash",
            "protein_sequence_group_id",
            "sequence_length",
            "group_size",
        ]
    ]
    return result.sort_values("protein_id", kind="stable").reset_index(drop=True)


def write_dataframe_csv(table: pd.DataFrame, path: Path) -> str:
    """Write deterministic UTF-8/LF CSV and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False, lineterminator="\n", float_format="%.15g")
    return sha256_file(path)


def write_sample_table(table: pd.DataFrame, processed_directory: Path) -> dict[str, object]:
    """Write CSV and Parquet forms and return file provenance."""
    processed_directory.mkdir(parents=True, exist_ok=True)
    csv_path = processed_directory / "davis_samples.csv"
    parquet_path = processed_directory / "davis_samples.parquet"
    csv_hash = write_dataframe_csv(table, csv_path)
    table.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
    return {
        "row_count": len(table),
        "csv": {"path": "data/processed/davis_samples.csv", "sha256": csv_hash, "bytes": csv_path.stat().st_size},
        "parquet": {
            "path": "data/processed/davis_samples.parquet",
            "sha256": sha256_file(parquet_path),
            "bytes": parquet_path.stat().st_size,
        },
    }


def read_sample_table(path: Path) -> pd.DataFrame:
    """Read the deterministic CSV while preserving identifier/string semantics."""
    string_columns = (
        "sample_id",
        "drug_id",
        "protein_id",
        "canonical_smiles",
        "protein_sequence",
        "protein_sequence_hash",
        "protein_sequence_group_id",
    )
    table = pd.read_csv(path, dtype={column: "string" for column in string_columns})
    validate_sample_table(table)
    return table
