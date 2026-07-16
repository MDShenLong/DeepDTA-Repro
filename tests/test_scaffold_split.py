from __future__ import annotations

import pandas as pd

from deepdta_repro.scaffold_split import audit_scaffold_partitions, create_scaffold_partitions


def _table() -> pd.DataFrame:
    smiles = ["c1ccccc1O", "c1ccccc1N", "C1CCCCC1", "CCO", "CCN", "c1ccncc1"]
    rows = []
    for drug_index, value in enumerate(smiles):
        for protein_index in range(3):
            rows.append({"valid_pair_index": len(rows), "drug_id": f"d{drug_index}",
                         "canonical_smiles": value, "protein_id": f"p{protein_index}", "pkd": 5.0})
    return pd.DataFrame(rows)


def test_scaffold_split_is_deterministic_and_leak_free() -> None:
    first_table, first = create_scaffold_partitions(_table(), seed=11, candidate_searches=100)
    second_table, second = create_scaffold_partitions(_table(), seed=11, candidate_searches=100)
    assert first_table.scaffold_id.tolist() == second_table.scaffold_id.tolist()
    assert all((first[name] == second[name]).all() for name in first)
    audit = audit_scaffold_partitions(first_table, first)
    assert audit["drug_overlap"] == audit["scaffold_overlap"] == 0
