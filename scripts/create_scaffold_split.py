"""Create and freeze the stage-6 scaffold-group split without label-aware search."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from deepdta_repro.data import read_sample_table
from deepdta_repro.data_download import sha256_file
from deepdta_repro.scaffold_split import audit_scaffold_partitions, create_scaffold_partitions
from deepdta_repro.splitting import freeze_standard_split, load_split_config


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sample_path = root / "data/processed/davis_samples.csv"
    config = load_split_config(root / "configs/splits/scaffold.yaml")
    if sha256_file(sample_path) != config.source_sample_sha256:
        raise ValueError("Sample table SHA-256 changed; refusing scaffold split")
    table = read_sample_table(sample_path)
    enriched, partitions = create_scaffold_partitions(table, seed=config.seed,
                                                       candidate_searches=config.candidate_searches)
    audit = audit_scaffold_partitions(enriched, partitions)
    metadata = freeze_standard_split(table, partitions, root / "data/splits/scaffold", config, audit)
    rows = []
    for name, indices in partitions.items():
        subset = enriched.iloc[indices]
        rows.append({"partition": name, "samples": len(indices), "drugs": subset.drug_id.nunique(),
                     "scaffolds": subset.scaffold_id.nunique(), "pkd_mean": subset.pkd.mean(),
                     "pkd_std": subset.pkd.std(ddof=0), "target_fraction": getattr(config, f"{name}_fraction"),
                     "actual_fraction": len(indices) / len(enriched)})
    output = root / "outputs/stage6/scaffold_split_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"partitions": rows, "metadata": metadata}, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(root / "outputs/stage6/scaffold_split_summary.csv", index=False)
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
