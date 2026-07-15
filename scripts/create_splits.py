"""Create four frozen Davis split protocols from the stable local sample table."""

from __future__ import annotations

import argparse
from pathlib import Path

from deepdta_repro.data import read_sample_table
from deepdta_repro.data_download import sha256_file
from deepdta_repro.leakage import audit_partitions
from deepdta_repro.splitting import (
    freeze_official_split,
    freeze_standard_split,
    grouped_split_indices,
    load_split_config,
    official_setting1_indices,
    random_split_indices,
)


def _check_source(config_path: Path, sample_path: Path):
    config = load_split_config(config_path)
    actual_hash = sha256_file(sample_path)
    if actual_hash != config.source_sample_sha256:
        raise ValueError(
            f"Source sample SHA-256 mismatch for {config.split_name}: "
            f"expected {config.source_sample_sha256}, got {actual_hash}"
        )
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    root = args.project_root
    sample_path = root / "data" / "processed" / "davis_samples.csv"
    if not sample_path.exists():
        raise FileNotFoundError("Run scripts/prepare_data.py before creating splits")
    table = read_sample_table(sample_path)
    config_root = root / "configs" / "splits"
    split_root = root / "data" / "splits"

    official_config = _check_source(config_root / "official_setting1.yaml", sample_path)
    official = official_setting1_indices(root / "data" / "raw" / "deepdta_davis")
    official_audits = [audit_partitions(table, variant) for variant in official]
    freeze_official_split(
        table,
        official,
        split_root / "official_setting1",
        official_config,
        official_audits,
    )

    random_config = _check_source(config_root / "random.yaml", sample_path)
    random_partitions = random_split_indices(
        len(table),
        fractions=(
            random_config.train_fraction,
            random_config.validation_fraction,
            random_config.test_fraction,
        ),
        seed=random_config.seed,
    )
    freeze_standard_split(
        table,
        random_partitions,
        split_root / "random",
        random_config,
        audit_partitions(table, random_partitions),
    )

    for filename, isolation in (
        ("cold_drug.yaml", "drug_id"),
        ("cold_protein.yaml", "protein_sequence_group_id"),
    ):
        config = _check_source(config_root / filename, sample_path)
        partitions = grouped_split_indices(
            table,
            config.group_column or isolation,
            fractions=(
                config.train_fraction,
                config.validation_fraction,
                config.test_fraction,
            ),
            seed=config.seed,
            candidate_searches=config.candidate_searches,
        )
        audit = audit_partitions(table, partitions, isolation_column=isolation)
        freeze_standard_split(
            table, partitions, split_root / config.split_name, config, audit
        )
    print(f"Frozen splits written below {split_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
