"""Build the final authoritative result table from immutable stage outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepdta_repro.data_download import sha256_file

METRICS = ("mse", "rmse", "mae", "r2", "pearson", "spearman", "ci")
SPLITS = ("official_setting1", "random", "cold_drug", "cold_protein", "scaffold")


def _split_hash(root: Path, split: str) -> str:
    return sha256_file(root / "data" / "splits" / split / "metadata.json")


def _record(*, split: str, model: str, variant: str, seed: int | None,
            metrics: dict[str, Any], parameter_count: int | None,
            training_seconds: float | None, device: str, config_id: str,
            source_stage: str, split_sha256: str, primary: bool,
            calibration_fit_partition: str | None = None,
            test_used_for_calibration: bool = False) -> dict[str, Any]:
    def finite_or_none(value: Any) -> Any:
        """Return JSON-safe metric values without inventing undefined scores."""
        if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            return None
        return value.item() if isinstance(value, np.generic) else value

    return {
        "split": split, "model": model, "result_variant": variant, "seed": seed,
        "is_primary_display": primary,
        **{name: finite_or_none(metrics.get(name)) for name in METRICS},
        "parameter_count": parameter_count, "training_seconds": training_seconds,
        "training_device": device, "split_metadata_sha256": split_sha256,
        "config_id": config_id, "source_stage": source_stage,
        "calibration_fit_partition": calibration_fit_partition,
        "test_used_for_calibration": test_used_for_calibration,
    }


def build_final_records(root: Path) -> list[dict[str, Any]]:
    stage4 = pd.read_csv(root / "outputs/metrics/experiment_results.csv")
    primary_metrics = pd.read_csv(root / "outputs/stage6/analysis/model_comparison.csv")
    stage5_seeds = pd.read_csv(root / "outputs/stage5/analysis/deepdta_seed_metrics.csv")
    graph_seeds = pd.read_csv(root / "outputs/stage6/analysis/graphdta_seed_metrics.csv")
    stage5_baselines = json.loads((root / "outputs/stage5/formal/baseline_runs.json").read_text(encoding="utf-8"))
    scaffold_refs = json.loads((root / "outputs/stage6/formal/scaffold_reference_runs.json").read_text(encoding="utf-8"))
    split_hashes = {split: _split_hash(root, split) for split in SPLITS}
    records: list[dict[str, Any]] = []

    # Deterministic primary baselines use the final stage-6 comparison metrics.
    model_mapping = {"Dummy": ("Dummy", "dummy_train_mean"), "Ridge": ("Ridge", "ridge_morgan512_aac20_length"),
                     "HistGradientBoosting": ("HistGradientBoosting", "hgb_fixed_stage5")}
    for split in SPLITS:
        for source_name, (display_name, config_id) in model_mapping.items():
            row = primary_metrics[(primary_metrics.split == split) & (primary_metrics.model == source_name)].iloc[0]
            runtime = None
            if split != "scaffold" and source_name in {"Ridge", "HistGradientBoosting"}:
                matches = [item for item in stage5_baselines if item["split"] == split and item["model"] == source_name and item["seed"] == 2025]
                runtime = float(matches[0]["runtime_seconds"]) if matches else None
            elif split != "scaffold" and source_name == "Dummy":
                old = stage4[(stage4.split == split) & (stage4.model == "DummyMean")].iloc[0]
                runtime = float(old.runtime_seconds)
            records.append(_record(split=split, model=display_name, variant="deterministic", seed=None,
                                   metrics=row.to_dict(), parameter_count=0 if source_name == "Dummy" else None,
                                   training_seconds=runtime, device="cpu", config_id=config_id,
                                   source_stage="stage6_primary_comparison", split_sha256=split_hashes[split], primary=True))

    # Stage-4 compact single-seed DeepDTA is retained as a clearly separate ablation.
    for split in SPLITS[:-1]:
        row = stage4[(stage4.split == split) & (stage4.model == "DeepDTA")].iloc[0]
        records.append(_record(split=split, model="DeepDTA-small", variant="single_seed", seed=2025,
                               metrics=row.to_dict(), parameter_count=5569, training_seconds=float(row.runtime_seconds),
                               device="cpu", config_id="stage4_deepdta_tiny_4epoch", source_stage="stage4",
                               split_sha256=split_hashes[split], primary=False))

    # Tuned DeepDTA individual seeds for old splits.
    deep_individual: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for row in stage5_seeds.to_dict("records"):
        item = _record(split=row["split"], model="DeepDTA-tuned", variant="single_seed", seed=int(row["seed"]),
                       metrics=row, parameter_count=int(row["parameter_count"]), training_seconds=float(row["training_seconds"]),
                       device="cuda", config_id=f"stage5_{row['model'].lower().replace('-', '_')}", source_stage="stage5",
                       split_sha256=split_hashes[row["split"]], primary=False)
        records.append(item); deep_individual[row["split"]].append(item)
    for item in scaffold_refs:
        if item["model"].startswith("DeepDTA") and "seed" in item:
            row = _record(split="scaffold", model="DeepDTA-tuned", variant="single_seed", seed=int(item["seed"]),
                          metrics=item["metrics"], parameter_count=int(item["parameter_count"]),
                          training_seconds=float(item["training_seconds"]), device="cuda",
                          config_id="stage6_scaffold_deepdta_medium", source_stage="stage6",
                          split_sha256=split_hashes["scaffold"], primary=False)
            records.append(row); deep_individual["scaffold"].append(row)

    # GraphDTA individual seeds.
    graph_individual: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for row in graph_seeds.to_dict("records"):
        item = _record(split=row["split"], model="GraphDTA", variant="single_seed", seed=int(row["seed"]), metrics=row,
                       parameter_count=int(row["parameter_count"]), training_seconds=float(row["training_seconds"]),
                       device="cuda", config_id=f"stage6_{row['candidate']}", source_stage="stage6",
                       split_sha256=split_hashes[row["split"]], primary=False)
        records.append(item); graph_individual[row["split"]].append(item)

    # Mean and ensemble remain distinct. Ensemble is the primary neural result.
    selected_stage5 = json.loads((root / "outputs/stage5/selection/selected_models.json").read_text(encoding="utf-8"))
    selected_graph = json.loads((root / "outputs/stage6/selection/selected_graph_models.json").read_text(encoding="utf-8"))
    for model, groups in (("DeepDTA-tuned", deep_individual), ("GraphDTA", graph_individual)):
        for split, values in groups.items():
            metric_mean = {name: float(np.mean([value[name] for value in values if value[name] is not None])) for name in METRICS}
            params = int(values[0]["parameter_count"])
            records.append(_record(split=split, model=model, variant="seed_mean", seed=None, metrics=metric_mean,
                                   parameter_count=params, training_seconds=float(np.mean([x["training_seconds"] for x in values])),
                                   device="cuda", config_id=values[0]["config_id"], source_stage=values[0]["source_stage"],
                                   split_sha256=split_hashes[split], primary=False))
            source_name = "DeepDTA" if model == "DeepDTA-tuned" else "GraphDTA"
            ensemble = primary_metrics[(primary_metrics.split == split) & (primary_metrics.model == source_name)].iloc[0]
            if model == "DeepDTA-tuned":
                config_id = (f"stage5_{selected_stage5[split]['model']}" if split != "scaffold"
                             else "stage6_scaffold_deepdta_medium")
                source_stage = "stage5" if split != "scaffold" else "stage6"
            else:
                config_id = f"stage6_{selected_graph[split]['candidate']}"
                source_stage = "stage6"
            records.append(_record(split=split, model=model, variant="three_seed_ensemble", seed=None,
                                   metrics=ensemble.to_dict(), parameter_count=params,
                                   training_seconds=float(sum(x["training_seconds"] for x in values)), device="cuda",
                                   config_id=config_id, source_stage=source_stage,
                                   split_sha256=split_hashes[split], primary=True))

    # Validation-only linear calibration is diagnostic and never a primary result.
    deep_calibration = json.loads(
        (root / "outputs/stage5/analysis/cold_drug_calibration.json").read_text(encoding="utf-8")
    )
    deep_primary = next(
        item for item in records
        if item["split"] == "cold_drug" and item["model"] == "DeepDTA-tuned"
        and item["result_variant"] == "three_seed_ensemble"
    )
    records.append(_record(
        split="cold_drug", model="DeepDTA-tuned", variant="validation_linear_calibrated",
        seed=None, metrics=deep_calibration["after"], parameter_count=deep_primary["parameter_count"],
        training_seconds=None, device="cpu", config_id="stage5_validation_linear_calibration",
        source_stage="stage5", split_sha256=split_hashes["cold_drug"], primary=False,
        calibration_fit_partition=deep_calibration["fit_partition"],
        test_used_for_calibration=bool(deep_calibration["test_used_for_fit"]),
    ))
    graph_calibration = json.loads(
        (root / "outputs/stage6/analysis/graphdta_calibration.json").read_text(encoding="utf-8")
    )
    for split, calibration in graph_calibration.items():
        graph_primary = next(
            item for item in records
            if item["split"] == split and item["model"] == "GraphDTA"
            and item["result_variant"] == "three_seed_ensemble"
        )
        records.append(_record(
            split=split, model="GraphDTA", variant="validation_linear_calibrated",
            seed=None, metrics=calibration["after"], parameter_count=graph_primary["parameter_count"],
            training_seconds=None, device="cpu", config_id="stage6_validation_linear_calibration",
            source_stage="stage6", split_sha256=split_hashes[split], primary=False,
            calibration_fit_partition=calibration["fit_partition"],
            test_used_for_calibration=bool(calibration["test_used_for_fit"]),
        ))
    return records


def write_final_results(root: Path) -> tuple[Path, Path]:
    records = build_final_records(root)
    output = root / "outputs/final"; output.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = output / "final_model_comparison.csv", output / "final_model_comparison.json"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    payload = {"schema_version": 1, "primary_display_rule":
               "Deterministic baselines and three-seed neural ensembles; single seeds and seed means are non-primary.",
               "record_count": len(records), "records": records}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return csv_path, json_path
