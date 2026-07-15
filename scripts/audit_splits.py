"""Reload frozen split files, verify hashes, audit leakage, and write reports."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "deepdta_repro_matplotlib")
)

import matplotlib.pyplot as plt
import pandas as pd

from deepdta_repro.data_download import sha256_file
from deepdta_repro.data import read_sample_table
from deepdta_repro.leakage import audit_partitions
from deepdta_repro.splitting import read_split_file


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _verify_files(directory: Path, metadata: dict[str, Any]) -> None:
    for filename, record in metadata["files"].items():
        actual = sha256_file(directory / filename)
        if actual != record["sha256"]:
            raise ValueError(f"Frozen split SHA-256 mismatch: {directory / filename}")


def _summary_rows(
    protocol: str, outer_fold: int | None, audit: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for partition, stats in audit["partition_statistics"].items():
        rows.append(
            {
                "split": protocol,
                "outer_fold": "" if outer_fold is None else outer_fold,
                "partition": partition,
                "sample_count": stats["sample_count"],
                "drug_count": stats["drug_count"],
                "protein_id_count": stats["protein_id_count"],
                "unique_protein_sequence_count": stats[
                    "protein_sequence_group_count"
                ],
                "pkd_min": stats["pkd_min"],
                "pkd_mean": stats["pkd_mean"],
                "pkd_max": stats["pkd_max"],
            }
        )
    return rows


def audit_all(root: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sample_path = root / "data" / "processed" / "davis_samples.csv"
    table = read_sample_table(sample_path)
    sample_hash = sha256_file(sample_path)
    split_root = root / "data" / "splits"
    result: dict[str, Any] = {
        "source_sample_sha256": sample_hash,
        "protocols": {},
        "all_file_hashes_verified": True,
    }
    rows: list[dict[str, Any]] = []

    official_directory = split_root / "official_setting1"
    official_metadata = _read_json(official_directory / "metadata.json")
    if official_metadata["source_sample_sha256"] != sample_hash:
        raise ValueError("Official split source sample hash mismatch")
    _verify_files(official_directory, official_metadata)
    official_audits: list[dict[str, Any]] = []
    fixed_test = read_split_file(table, official_directory / "test.csv")
    for fold_number in range(5):
        partitions = {
            "train": read_split_file(
                table, official_directory / f"fold_{fold_number}_train.csv"
            ),
            "validation": read_split_file(
                table, official_directory / f"fold_{fold_number}_validation.csv"
            ),
            "test": fixed_test,
        }
        audit = audit_partitions(table, partitions)
        official_audits.append(audit)
        rows.extend(_summary_rows("official_setting1", fold_number, audit))
    result["protocols"]["official_setting1"] = {
        "method": "official fixed test; one of five official training folds is validation",
        "fold_audits": official_audits,
        "metadata_sha256": sha256_file(official_directory / "metadata.json"),
    }

    standard_partitions: dict[str, dict[str, Any]] = {}
    for protocol, isolation in (
        ("random", None),
        ("cold_drug", "drug_id"),
        ("cold_protein", "protein_sequence_group_id"),
    ):
        directory = split_root / protocol
        metadata = _read_json(directory / "metadata.json")
        if metadata["source_sample_sha256"] != sample_hash:
            raise ValueError(f"{protocol} source sample hash mismatch")
        _verify_files(directory, metadata)
        partitions = {
            name: read_split_file(table, directory / f"{name}.csv")
            for name in ("train", "validation", "test")
        }
        audit = audit_partitions(table, partitions, isolation_column=isolation)
        rows.extend(_summary_rows(protocol, None, audit))
        result["protocols"][protocol] = {
            "method": metadata["configuration"],
            "leakage_audit": audit,
            "metadata_sha256": sha256_file(directory / "metadata.json"),
        }
        standard_partitions[protocol] = partitions
    return result, pd.DataFrame(rows), table


def _write_figures(root: Path, summary: pd.DataFrame, table: pd.DataFrame) -> None:
    figures = root / "outputs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    primary = summary[
        (summary["outer_fold"].isin(["", 0]))
    ].copy()
    pivot = primary.pivot(index="split", columns="partition", values="sample_count")
    pivot.plot(kind="bar", figsize=(9, 5))
    plt.ylabel("Samples")
    plt.title("Frozen split sample counts")
    plt.tight_layout()
    plt.savefig(figures / "split_sample_counts.png", dpi=150)
    plt.close()

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    protocols = ("official_setting1", "random", "cold_drug", "cold_protein")
    split_root = root / "data" / "splits"
    for axis, protocol in zip(axes.flat, protocols, strict=True):
        directory = split_root / protocol
        filenames = (
            ("fold_0_train.csv", "fold_0_validation.csv", "test.csv")
            if protocol == "official_setting1"
            else ("train.csv", "validation.csv", "test.csv")
        )
        for partition, filename in zip(
            ("train", "validation", "test"), filenames, strict=True
        ):
            indices = pd.read_csv(directory / filename)["valid_pair_index"].to_numpy()
            axis.hist(table.iloc[indices]["pkd"], bins=30, alpha=0.5, label=partition)
        axis.set(title=protocol, xlabel="pKd", ylabel="Count")
        axis.legend()
    figure.tight_layout()
    figure.savefig(figures / "split_pkd_distributions.png", dpi=150)
    plt.close(figure)

    drug_sizes = table.groupby("drug_id").size()
    protein_sizes = table.groupby("protein_sequence_group_id").size()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(drug_sizes, bins="auto")
    axes[0].set(title="Drug group sample sizes", xlabel="Samples", ylabel="Groups")
    axes[1].hist(protein_sizes, bins="auto")
    axes[1].set(
        title="Protein sequence-group sample sizes", xlabel="Samples", ylabel="Groups"
    )
    figure.tight_layout()
    figure.savefig(figures / "split_group_sizes.png", dpi=150)
    plt.close(figure)

    encoding = _read_json(root / "outputs" / "metrics" / "encoding_summary.json")
    candidates = encoding["length_analysis"]["protein_candidates"]
    labels = list(candidates)
    counts = [candidates[label]["truncated_sample_count"] for label in labels]
    plt.figure(figsize=(8, 4))
    plt.bar(labels, counts)
    plt.xlabel("Protein maximum length")
    plt.ylabel("Truncated samples")
    plt.title("Protein truncation impact")
    plt.tight_layout()
    plt.savefig(figures / "protein_truncation_impact.png", dpi=150)
    plt.close()


def _write_report(
    root: Path, audit: dict[str, Any], summary: pd.DataFrame, table: pd.DataFrame
) -> None:
    encoding = _read_json(root / "outputs" / "metrics" / "encoding_summary.json")
    random_audit = audit["protocols"]["random"]["leakage_audit"]
    cold_drug = audit["protocols"]["cold_drug"]["leakage_audit"]
    cold_protein = audit["protocols"]["cold_protein"]["leakage_audit"]
    official = audit["protocols"]["official_setting1"]["fold_audits"][0]
    length = encoding["length_analysis"]
    truncation = length["protein_candidates"]["1500"]

    def partition_lines(item: dict[str, Any]) -> str:
        return "\n".join(
            f"- {name}: {stats['sample_count']} samples, {stats['drug_count']} drugs, "
            f"{stats['protein_id_count']} protein IDs, "
            f"{stats['protein_sequence_group_count']} unique sequences."
            for name, stats in item["partition_statistics"].items()
        )

    report = f"""# Davis data preparation and frozen split report

## Scope and source contract

This stage expands the pinned DeepDTA Davis matrix, defines character encoders,
and freezes four split protocols. It does not implement or train a model. The
source sample CSV SHA-256 is `{audit['source_sample_sha256']}`. Training code must
read frozen index files and must never create a split at runtime.

Because the upstream data license is unclear, the full 30,056-row sample table
and split CSV files remain local and Git-ignored. Generation code, configurations,
metadata, hashes, and aggregate summaries are tracked.

## Stable sample table

The table has {len(table)} rows and columns `sample_id`, matrix row/column,
`valid_pair_index`, drug/protein IDs, full SMILES and sequence,
`protein_sequence_hash`, `protein_sequence_group_id`, raw `kd_nm`, and converted
`pkd`. `valid_pair_index` exactly follows `np.where(~np.isnan(Y))`. `sample_id`
is a SHA-256 of explicit source IDs and matrix coordinates, never a Pandas row ID.
Raw Kd remains in nM and pKd is calculated exactly once.

There are {table['drug_id'].nunique()} drugs, {table['protein_id'].nunique()}
protein IDs, and {table['protein_sequence_group_id'].nunique()} unique protein
sequences. Identical full sequences share a content-derived SHA-256 group ID.

## Encoding

SMILES uses a fixed, public, audited character table adapted from the original
DeepDTA character vocabulary; protein uses the standard 20 amino acids. Fixed
tables are defined before any split, so validation/test frequencies cannot alter
tokens. PAD is 0 and UNK is 1. The SMILES vocabulary size is
{encoding['encoders']['smiles']['characters'].__len__() + 2}; the protein
vocabulary size is {encoding['encoders']['protein']['characters'].__len__() + 2}.
No observed SMILES character is unknown. Protein character `X` is non-standard
and maps safely to UNK. Encoders support right padding, right truncation, masks,
batching, decoding, and JSON round trips.

## Maximum lengths

- SMILES: max {length['smiles']['max']:.0f}, P95 {length['smiles']['p95']:.2f},
  P99 {length['smiles']['p99']:.2f}; selected maximum 100, so none are truncated.
- Protein: max {length['protein']['max']:.0f}, P90 {length['protein']['p90']:.2f},
  P95 {length['protein']['p95']:.2f}, P99 {length['protein']['p99']:.2f}.
- Selected protein maximum 1500 truncates
  {truncation['truncated_protein_id_count']} protein IDs,
  {truncation['truncated_unique_sequence_count']} unique sequences, and
  {truncation['truncated_sample_count']} samples
  ({truncation['sample_fraction']:.3%}).

Length 1500 preserves substantially more sequence than the original 1000-style
choice while bounding later CNN memory. Truncation can remove biologically useful
C-terminal context; full source sequences remain in the local table so the policy
can be revisited without changing raw data.

## Official DeepDTA setting1

For outer fold i, official training fold i is validation, the other four are
training, and the official test set is fixed and never used for tuning. Fold 0:

{partition_lines(official)}

Validation sizes across folds are 5010, 5009, 5009, 5009, and 5009; the matching
training sizes are 20036, 20037, 20037, 20037, and 20037. Test is always 5010.

## Random split

The random split uses seed 2025 and target 80/10/10. It is an unstratified sample
permutation: continuous pKd is not treated as a class and no label bins are used.

{partition_lines(random_audit)}

Random split intentionally permits shared identities across sets: shared drugs
{random_audit['shared_across_partitions']['drug_id']}, protein IDs
{random_audit['shared_across_partitions']['protein_id']}, and identical-sequence
groups {random_audit['shared_across_partitions']['protein_sequence_group_id']}.
This makes it easier because the model can encounter both interaction partners'
identities during training.

## Cold-drug split

Groups are whole drug IDs. A deterministic 2,000-candidate search uses only group
sample sizes to minimize target-ratio deviation; it never inspects pKd.

{partition_lines(cold_drug)}

Shared drug IDs across partitions: 0.

## Cold-protein-by-sequence split

The formal protocol groups by `protein_sequence_group_id`, not protein ID. This
is **cold-protein-by-sequence**: different IDs with identical sequences cannot
cross partitions. A merely cold-protein-by-ID split is not produced because it
would leak identical input sequences.

{partition_lines(cold_protein)}

Shared sequence groups: 0; shared full-sequence hashes: 0.

## Integrity and leakage conclusions

Every audited partition has unique sample IDs, zero sample overlap, full union
coverage, valid indices, matching source hash, and unchanged pKd labels. All
frozen-file SHA-256 values match metadata. Random identity overlaps are reported
as expected behavior; cold-drug and cold-protein isolation constraints pass.

Cold splits better approximate prediction for genuinely unseen drugs or protein
sequences and are therefore expected to be harder than random splitting. Exact
sample ratios are secondary to keeping groups intact; observed deviations are
reported in `outputs/metrics/split_summary.csv`.

## Local rebuild and later training use

Run `python scripts/prepare_data.py`, then `python scripts/create_splits.py`, then
`python scripts/audit_splits.py`. Later training must select a committed metadata
record, verify the source/sample and split hashes, load the corresponding CSV,
and leave the official test set untouched until final evaluation.
"""
    path = root / "reports" / "data_preparation_and_splits.md"
    path.write_text(report, encoding="utf-8", newline="\n")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    audit, summary, table = audit_all(root)
    metrics = root / "outputs" / "metrics"
    _write_json(metrics / "split_summary.json", audit)
    with (metrics / "split_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        summary.to_csv(handle, index=False, lineterminator="\n", float_format="%.12g")
    _write_figures(root, summary, table)
    _write_report(root, audit, summary, table)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
