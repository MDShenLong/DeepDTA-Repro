from __future__ import annotations

import json
from pathlib import Path

import yaml

from deepdta_repro.data_download import sha256_file
from deepdta_repro.dataset import load_frozen_split

ROOT = Path(__file__).resolve().parents[1]


def test_stage6_preregistered_seeds_and_test_policy() -> None:
    value = yaml.safe_load((ROOT / "configs/stage6/protocol.yaml").read_text(encoding="utf-8"))
    assert value["seeds"] == [2025, 3407, 7919]
    assert value["graph_candidates"] == ["gcn24_mean", "gcn32_max"]
    assert value["test_policy"] == "evaluate_only_after_validation_selection"


def test_stage6_selection_records_no_test_access() -> None:
    candidates = json.loads((ROOT / "outputs/stage6/selection/graph_candidate_results.json").read_text(encoding="utf-8"))
    assert len(candidates) == 10
    assert all(record["test_accessed"] is False for record in candidates)
    selected = json.loads((ROOT / "outputs/stage6/selection/selected_graph_models.json").read_text(encoding="utf-8"))
    assert set(selected) == {"official_setting1", "random", "cold_drug", "cold_protein", "scaffold"}
    assert all(record["test_accessed"] is False for record in selected.values())


def test_old_hashes_and_scaffold_frozen_split_are_valid() -> None:
    assert sha256_file(ROOT / "data/processed/davis_samples.csv") == "373f393008a176995773db5fd096c6efd65447008af4e92fcc2ec5aaeaef5aee"
    assert sha256_file(ROOT / "outputs/metrics/experiment_results.json") == "11386c5013fc69456981be2042f05124ed651a3d49339cba8f9ef025f35b561a"
    assert sha256_file(ROOT / "outputs/stage5/analysis/ensemble_and_baseline_metrics.csv") == "f82311a767ff0dc0c60bfea5581ea5e11d8ed40abb3360ea2db855ebb93a8fb7"
    split = load_frozen_split(ROOT, "scaffold")
    assert sum(len(values) for values in split.partitions.values()) == 30056
