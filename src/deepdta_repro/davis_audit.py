"""Read-only structure parsing and audit utilities for DeepDTA Davis data."""

from __future__ import annotations

import csv
import json
import os
import pickle
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "deepdta_repro_matplotlib")
)

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray


class DataFormatError(ValueError):
    """Raised when a Davis source file violates the documented structure."""


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    """Allow only the NumPy globals required by the official matrix pickle."""

    _ALLOWED_GLOBALS = {
        ("_codecs", "encode"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self._ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked pickle global: {module}.{name}")


def _restricted_numpy_load(handle: BinaryIO) -> Any:
    return _RestrictedNumpyUnpickler(handle, encoding="latin1").load()


def load_json_dictionary(path: Path) -> dict[str, str]:
    """Load an insertion-ordered JSON object whose keys and values are strings."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataFormatError(f"Cannot parse JSON dictionary {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DataFormatError(f"Expected a JSON object in {path}")
    if not all(isinstance(key, str) and isinstance(item, str) for key, item in value.items()):
        raise DataFormatError(f"All keys and values must be strings in {path}")
    return value


def load_affinity_matrix(path: Path) -> NDArray[np.float64]:
    """Load the official pickled NumPy matrix using a restricted unpickler."""
    try:
        with path.open("rb") as handle:
            value = _restricted_numpy_load(handle)
    except (OSError, pickle.UnpicklingError, EOFError) as exc:
        raise DataFormatError(f"Cannot parse affinity matrix {path}: {exc}") from exc
    if not isinstance(value, np.ndarray) or value.ndim != 2:
        raise DataFormatError(f"Affinity matrix must be a two-dimensional NumPy array: {path}")
    if not np.issubdtype(value.dtype, np.number):
        raise DataFormatError(f"Affinity matrix must have a numeric dtype: {path}")
    return np.asarray(value, dtype=np.float64)


def kd_nm_to_pkd(values: ArrayLike, *, allow_nan: bool = False) -> NDArray[np.float64]:
    """Convert dissociation constants from nM to pKd.

    The formula is ``pKd = -log10(Kd / 1e9)``. Zero, negative, and infinite
    values are always rejected. Missing values are rejected unless
    ``allow_nan=True``, in which case NaN positions remain NaN.
    """
    kd = np.asarray(values, dtype=np.float64)
    if np.any(np.isinf(kd)):
        raise ValueError("Kd values must be finite or NaN")
    if np.any(kd <= 0):
        raise ValueError("Kd values must be strictly positive in nM")
    if not allow_nan and np.any(np.isnan(kd)):
        raise ValueError("Kd values contain missing values")
    with np.errstate(invalid="ignore"):
        return -np.log10(kd / 1e9)


def load_fold_indices(path: Path) -> Any:
    """Load an official fold JSON file without interpreting its shape."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataFormatError(f"Cannot parse fold file {path}: {exc}") from exc


def _validate_index_list(value: Any, *, label: str, valid_count: int) -> list[int]:
    if not isinstance(value, list) or not all(type(index) is int for index in value):
        raise DataFormatError(f"{label} must be a JSON list of integer indices")
    invalid = [index for index in value if index < 0 or index >= valid_count]
    if invalid:
        raise DataFormatError(f"{label} contains out-of-range indices: {invalid[:5]}")
    if len(value) != len(set(value)):
        raise DataFormatError(f"{label} contains duplicate indices")
    return value


def validate_folds(train_folds: Any, test_fold: Any, valid_count: int) -> dict[str, Any]:
    """Validate range, uniqueness, disjointness, and coverage of official folds."""
    if not isinstance(train_folds, list) or len(train_folds) != 5:
        raise DataFormatError("Training fold file must contain exactly five index lists")
    checked_train = [
        _validate_index_list(fold, label=f"train_fold[{number}]", valid_count=valid_count)
        for number, fold in enumerate(train_folds)
    ]
    checked_test = _validate_index_list(
        test_fold, label="test_fold", valid_count=valid_count
    )
    flattened_train = [index for fold in checked_train for index in fold]
    if len(flattened_train) != len(set(flattened_train)):
        raise DataFormatError("Training fold lists overlap each other")
    train_set = set(flattened_train)
    test_set = set(checked_test)
    overlap = train_set & test_set
    if overlap:
        raise DataFormatError(f"Training and test indices overlap: {sorted(overlap)[:5]}")
    covered = train_set | test_set
    if len(covered) != valid_count:
        missing = sorted(set(range(valid_count)) - covered)
        raise DataFormatError(
            f"Fold indices do not cover all valid samples; missing {len(missing)}"
        )
    return {
        "train_fold_count": len(checked_train),
        "train_fold_sizes": [len(fold) for fold in checked_train],
        "train_union_size": len(train_set),
        "test_size": len(checked_test),
        "test_is_fixed": True,
        "out_of_range_count": 0,
        "duplicate_index_count": 0,
        "train_test_overlap_count": 0,
        "covered_valid_sample_count": len(covered),
        "covers_all_valid_samples": True,
    }


def _numeric_summary(values: ArrayLike) -> dict[str, float | int]:
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise DataFormatError("Cannot summarize an empty numeric array")
    return {
        "count": int(data.size),
        "min": float(np.min(data)),
        "q25": float(np.quantile(data, 0.25)),
        "median": float(np.median(data)),
        "mean": float(np.mean(data)),
        "q75": float(np.quantile(data, 0.75)),
        "max": float(np.max(data)),
        "std": float(np.std(data)),
    }


def _sequence_summary(values: list[str]) -> dict[str, Any]:
    counts = Counter(values)
    lengths = np.asarray([len(value) for value in values], dtype=np.int64)
    return {
        "empty_count": sum(not value for value in values),
        "unique_value_count": len(counts),
        "duplicate_value_group_count": sum(count > 1 for count in counts.values()),
        "entries_in_duplicate_groups": sum(count for count in counts.values() if count > 1),
        "character_set": sorted(set().union(*(set(value) for value in values))),
        "length": _numeric_summary(lengths),
    }


def audit_davis(raw_directory: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, str], NDArray[np.float64]]:
    """Parse and validate Davis source data without modifying any raw file."""
    ligands = load_json_dictionary(raw_directory / "ligands_can.txt")
    proteins = load_json_dictionary(raw_directory / "proteins.txt")
    matrix = load_affinity_matrix(raw_directory / "Y")
    expected_shape = (len(ligands), len(proteins))
    if matrix.shape != expected_shape:
        raise DataFormatError(
            f"Matrix shape {matrix.shape} does not match dictionaries {expected_shape}"
        )

    missing_mask = np.isnan(matrix)
    finite_mask = np.isfinite(matrix)
    invalid_infinite_count = int(np.isinf(matrix).sum())
    if invalid_infinite_count:
        raise DataFormatError("Affinity matrix contains infinite Kd values")
    valid_rows, valid_columns = np.where(~missing_mask)
    valid_kd = matrix[valid_rows, valid_columns]
    if np.any(valid_kd <= 0):
        raise DataFormatError("Affinity matrix contains non-positive experimental Kd values")
    valid_pkd = kd_nm_to_pkd(valid_kd)

    train_folds = load_fold_indices(raw_directory / "folds" / "train_fold_setting1.txt")
    test_fold = load_fold_indices(raw_directory / "folds" / "test_fold_setting1.txt")
    fold_summary = validate_folds(train_folds, test_fold, len(valid_kd))
    test_array = np.asarray(test_fold, dtype=np.int64)
    fold_summary["mapping_rule"] = (
        "Fold index i maps to np.where(~np.isnan(Y)) row/column arrays at position i "
        "(NumPy row-major order)."
    )
    fold_summary["first_test_mapping"] = {
        "fold_index": int(test_array[0]),
        "drug_matrix_index": int(valid_rows[test_array[0]]),
        "protein_matrix_index": int(valid_columns[test_array[0]]),
    }

    summary = {
        "dataset_name": "Davis (DeepDTA repository version)",
        "dictionary_format": "JSON object; insertion order defines matrix axis order",
        "affinity_matrix_format": "pickled two-dimensional NumPy array",
        "affinity_unit": "nM (Kd)",
        "missing_value_representation": "IEEE NaN",
        "drug_count": len(ligands),
        "protein_count": len(proteins),
        "matrix_shape": list(matrix.shape),
        "matrix_cell_count": int(matrix.size),
        "missing_affinity_count": int(missing_mask.sum()),
        "finite_affinity_count": int(finite_mask.sum()),
        "valid_pair_count": int(valid_kd.size),
        "infinite_affinity_count": invalid_infinite_count,
        "ligands": _sequence_summary(list(ligands.values())),
        "proteins": _sequence_summary(list(proteins.values())),
        "kd_nm": _numeric_summary(valid_kd),
        "pkd": _numeric_summary(valid_pkd),
        "pkd_formula": "pKd = -log10(Kd_nM / 1e9)",
        "folds": fold_summary,
    }
    return summary, ligands, proteins, matrix


def write_summary_json(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_statistics_csv(
    ligands: dict[str, str], proteins: dict[str, str], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("entity_type", "source_id", "sequence_length"))
        writer.writerows(("drug_smiles", key, len(value)) for key, value in ligands.items())
        writer.writerows(("protein", key, len(value)) for key, value in proteins.items())


def write_distribution_figures(
    ligands: dict[str, str],
    proteins: dict[str, str],
    matrix: NDArray[np.float64],
    figure_directory: Path,
) -> None:
    figure_directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist([len(value) for value in ligands.values()], bins="auto")
    axes[0].set(title="SMILES length distribution", xlabel="Characters", ylabel="Count")
    axes[1].hist([len(value) for value in proteins.values()], bins="auto")
    axes[1].set(title="Protein length distribution", xlabel="Residues", ylabel="Count")
    figure.tight_layout()
    figure.savefig(figure_directory / "davis_sequence_lengths.png", dpi=150)
    plt.close(figure)

    kd = matrix[np.isfinite(matrix)]
    pkd = kd_nm_to_pkd(kd)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(kd, bins="auto")
    axes[0].set(title="Davis Kd distribution", xlabel="Kd (nM)", ylabel="Count")
    axes[1].hist(pkd, bins="auto")
    axes[1].set(title="Davis pKd distribution", xlabel="pKd", ylabel="Count")
    figure.tight_layout()
    figure.savefig(figure_directory / "davis_affinity_distributions.png", dpi=150)
    plt.close(figure)


def _format_hash_table(manifest: dict[str, Any]) -> str:
    rows = ["| File | Bytes | SHA-256 |", "| --- | ---: | --- |"]
    for entry in manifest["files"]:
        rows.append(
            f"| `{entry['local_relative_path']}` | {entry['byte_size']} | "
            f"`{entry['sha256']}` |"
        )
    return "\n".join(rows)


def write_audit_report(summary: dict[str, Any], manifest: dict[str, Any], path: Path) -> None:
    """Write a human-readable report based only on parsed values and provenance."""
    kd = summary["kd_nm"]
    pkd = summary["pkd"]
    folds = summary["folds"]
    matches_paper_scale = (
        summary["drug_count"] == 68
        and summary["protein_count"] == 442
        and summary["valid_pair_count"] == 30056
    )
    report = f"""# Davis data acquisition and audit

## Scope

This is a read-only structural audit of the Davis files distributed in the
official DeepDTA author repository. It does not create modeling samples, define
new splits, encode sequences, or train a model.

## Source, version, and citation

- Repository: {manifest['source_repository']}
- Immutable source commit: `{manifest['dataset_version']}`
- Retrieval time (UTC): `{manifest['retrieval_time_utc']}`
- DeepDTA citation: Ozturk H, Ozgur A, Ozkirimli E. *DeepDTA: deep drug-target
  binding affinity prediction.* Bioinformatics 34(17), i821-i829 (2018).
  doi:10.1093/bioinformatics/bty593.
- Original Davis citation: Davis MI et al. *Comprehensive analysis of kinase
  inhibitor selectivity.* Nature Biotechnology 29, 1046-1051 (2011).
  doi:10.1038/nbt.1990.

The repository and its data directory did not provide a clear license statement
during this audit. The manifest therefore records `license_status: unclear`.
Public visibility is not treated as permission to redistribute; raw files remain
Git-ignored.

## Downloaded files and hashes

{_format_hash_table(manifest)}

Every URL is a `raw.githubusercontent.com` URL pinned to the commit above. The
downloader rejects empty and HTML responses, writes into a temporary file, and
uses an atomic replace only after validation.

## Raw structure and observed counts

- `ligands_can.txt`: JSON object; insertion order maps its {summary['drug_count']}
  canonical SMILES records to matrix rows.
- `proteins.txt`: JSON object; insertion order maps its {summary['protein_count']}
  amino-acid sequences to matrix columns.
- `Y`: restricted-unpickled NumPy array with shape
  `{summary['matrix_shape']}` and Kd values in nM.
- Missing representation: `{summary['missing_value_representation']}`.
- Matrix cells: {summary['matrix_cell_count']}; missing:
  {summary['missing_affinity_count']}; valid experimental pairs:
  {summary['valid_pair_count']}.

SMILES empty records: {summary['ligands']['empty_count']}; duplicate-value
groups: {summary['ligands']['duplicate_value_group_count']}. Protein empty
records: {summary['proteins']['empty_count']}; duplicate-value groups:
{summary['proteins']['duplicate_value_group_count']}.

The observed scale {'matches' if matches_paper_scale else 'does not exactly match'}
the commonly reported DeepDTA Davis scale of 68 drugs, 442 proteins, and 30,056
pairs. This statement is based on the downloaded files rather than assumed
constants.

## Sequence and character audit

- SMILES length: min {summary['ligands']['length']['min']:.0f}, median
  {summary['ligands']['length']['median']:.1f}, max
  {summary['ligands']['length']['max']:.0f}.
- Protein length: min {summary['proteins']['length']['min']:.0f}, median
  {summary['proteins']['length']['median']:.1f}, max
  {summary['proteins']['length']['max']:.0f}.
- SMILES characters: `{''.join(summary['ligands']['character_set'])}`
- Protein characters: `{''.join(summary['proteins']['character_set'])}`

Per-record lengths are in `outputs/metrics/davis_entity_lengths.csv`; plots are
in `outputs/figures/`. These generated artifacts are Git-ignored and can be
regenerated.

## Kd and pKd

The source Kd unit is nM. DeepDTA documents the conversion:

`pKd = -log10(Kd_nM / 1e9)`

- Raw Kd range: {kd['min']:.12g} to {kd['max']:.12g} nM.
- Converted pKd range: {pkd['min']:.12g} to {pkd['max']:.12g}.

The conversion function rejects zero, negative, infinite, and (by default)
missing inputs. It can explicitly preserve NaN when requested. Raw `Y` is never
modified; Kd and pKd remain separately named.

## Official fold structure and mapping

- Training/validation partition file: five disjoint lists of sizes
  `{folds['train_fold_sizes']}`; union size {folds['train_union_size']}.
- Fixed test list size: {folds['test_size']}.
- Coverage: {folds['covered_valid_sample_count']} of
  {summary['valid_pair_count']} valid matrix entries.
- Out-of-range indices: {folds['out_of_range_count']}.
- Duplicate indices: {folds['duplicate_index_count']}.
- Train/test overlap: {folds['train_test_overlap_count']}.

Fold indices address the arrays returned by `np.where(~np.isnan(Y))`, not the
raw flattened matrix directly. The row array gives the drug index and the column
array gives the protein index. The test set is one fixed list shared across the
five cross-validation choices; the five training lists are partitions used to
construct training/validation combinations.

## Data quality and version risks

- The files parsed consistently: dictionary sizes match matrix axes and the fold
  union covers every valid pair exactly once across train partitions and test.
- A pickle is not intrinsically safe. This project uses a restricted unpickler
  that permits only the NumPy reconstruction globals needed by `Y`; it does not
  execute repository scripts.
- Sequence identity quality and biological identifier correctness are not
  repaired in this stage. The audit preserves the author-repository version.
- License status remains unclear, so raw data must not be committed or
  redistributed from this repository without separate permission review.

## Why the TDC version is not mixed here

TDC may normalize, filter, or revise targets and samples. That can change protein
and pair counts, identifiers, ordering, and consequently every fold index. Mixing
TDC entities or affinities with the DeepDTA matrices/folds would create a dataset
with invalid provenance and potentially incorrect index mappings. TDC may later
serve as an explicitly separate cross-check, never as an in-place replacement.

## Next-stage recommendation

Freeze derived sample indices from this exact manifest and commit only those
small provenance/split artifacts. Build vocabularies from fixed public alphabets
or training data only, validate leakage separately for random, cold-drug, and
cold-protein protocols, and keep the official fixed test fold distinct from any
new pedagogical split design.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8", newline="\n")
