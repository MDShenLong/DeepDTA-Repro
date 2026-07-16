"""Run preregistered stage-5 validation selection and frozen formal experiments."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from deepdta_repro.baselines import HistGradientBoostingAffinityRegressor, RidgeAffinityRegressor
from deepdta_repro.dataset import AffinityDataset, create_dataloader, load_encoders, load_frozen_split
from deepdta_repro.features import FeatureConfig, build_feature_matrix
from deepdta_repro.metrics import regression_metrics
from deepdta_repro.models import DeepDTA, load_model_config
from deepdta_repro.training import load_checkpoint, load_training_config, predict_model, select_device, set_global_seed, train_model

SPLITS = ("official_setting1", "random", "cold_drug", "cold_protein")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_protocol(root: Path) -> dict[str, object]:
    value = yaml.safe_load((root / "configs/stage5/protocol.yaml").read_text(encoding="utf-8"))
    if value.get("seeds") != [2025, 3407, 7919]:
        raise ValueError("Stage-5 seeds differ from the preregistered protocol")
    return value


def _loaders(root: Path, split: str, fold: int, seed: int, batch_size: int, partitions: tuple[str, ...]):
    frozen = load_frozen_split(root, split, fold=fold)
    smiles, protein = load_encoders(root)
    result = {}
    for name in partitions:
        dataset = AffinityDataset(frozen.table, frozen.partitions[name], smiles, protein)
        result[name] = create_dataloader(dataset, batch_size=batch_size, shuffle=name == "train", seed=seed)
    return frozen, smiles, protein, result


def _prediction_frame(truth: np.ndarray, prediction: np.ndarray, indices: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"sample_index": indices, "y_true": truth, "y_pred": prediction})


def _candidate(root: Path, split: str, model_name: str) -> dict[str, object]:
    summary_path = root / "outputs/stage5/selection" / split / model_name / "summary.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        if cached.get("test_accessed") is False and cached.get("split") == split and cached.get("model") == model_name:
            print(f"reuse completed validation candidate {split} {model_name}", flush=True)
            return cached
    seed = int(_load_protocol(root)["selection_seed"])
    model_path = root / ("configs/models/deepdta.yaml" if model_name == "tiny" else "configs/stage5/medium_model.yaml")
    training_path = root / ("configs/experiments/base.yaml" if model_name == "tiny" else "configs/stage5/medium_training.yaml")
    training_config = load_training_config(training_path)
    folds = range(5) if split == "official_setting1" else (0,)
    frames: list[pd.DataFrame] = []
    fold_records = []
    for fold in folds:
        frozen, smiles, protein, loaders = _loaders(root, split, fold, seed, training_config.batch_size, ("train", "validation"))
        config = load_model_config(model_path, smiles_vocab_size=smiles.vocabulary_size, protein_vocab_size=protein.vocabulary_size)
        set_global_seed(seed)
        model = DeepDTA(config)
        label = f"fold_{fold}" if split == "official_setting1" else "single"
        output = root / "outputs/stage5/selection" / split / model_name / label
        if model_name == "tiny":
            source = root / "outputs/experiments" / split / "deepdta/formal" / label / "best_checkpoint.pt"
            if not source.exists():
                raise FileNotFoundError(f"Stage-4 tiny checkpoint missing: {source}")
            checkpoint = load_checkpoint(source, model, device="cpu")
            elapsed = 0.0
            best_epoch = int(checkpoint["best_epoch"])
        else:
            training = train_model(model, loaders["train"], loaders["validation"], training_config, output, device=torch.device("cpu"))
            elapsed = float(training["elapsed_seconds"])
            best_epoch = int(training["best_epoch"])
        truth, prediction, indices = predict_model(model, loaders["validation"], device=torch.device("cpu"))
        frame = _prediction_frame(truth, prediction, indices)
        output.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output / "validation_predictions.csv", index=False)
        metrics = regression_metrics(truth, prediction)
        fold_records.append({"fold": fold, "metrics": metrics, "best_epoch": best_epoch, "training_seconds": elapsed})
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    metrics = regression_metrics(combined.y_true, combined.y_pred)
    record = {"split": split, "model": model_name, "selection_seed": seed, "validation_metrics": metrics,
              "folds": fold_records, "parameter_count": model.parameter_count, "test_accessed": False}
    _write_json(summary_path, record)
    return record


def select_candidates(root: Path) -> None:
    results = []
    selected = {}
    for split in SPLITS:
        candidates = [_candidate(root, split, name) for name in ("tiny", "medium")]
        results.extend(candidates)
        winner = min(candidates, key=lambda x: (x["validation_metrics"]["rmse"], x["validation_metrics"]["mae"]))
        selected[split] = {"model": winner["model"], "validation_metrics": winner["validation_metrics"],
                           "selection_seed": 2025, "selection_rule": "minimum RMSE; MAE tie-break", "test_accessed": False}
        print(f"selected {split}: {winner['model']} validation RMSE={winner['validation_metrics']['rmse']:.6f}", flush=True)
    _write_json(root / "outputs/stage5/selection/candidate_results.json", results)
    _write_json(root / "outputs/stage5/selection/selected_models.json", selected)


def _formal_deep(root: Path, split: str, model_name: str, seed: int) -> dict[str, object]:
    model_path = root / ("configs/models/deepdta.yaml" if model_name == "tiny" else "configs/stage5/medium_model.yaml")
    training_path = root / ("configs/experiments/base.yaml" if model_name == "tiny" else "configs/stage5/medium_training.yaml")
    training_config = replace(load_training_config(training_path), seed=seed)
    folds = range(5) if split == "official_setting1" else (0,)
    test_frames, validation_frames, records = [], [], []
    device = select_device()
    for fold in folds:
        frozen, smiles, protein, loaders = _loaders(root, split, fold, seed, training_config.batch_size, ("train", "validation", "test"))
        config = load_model_config(model_path, smiles_vocab_size=smiles.vocabulary_size, protein_vocab_size=protein.vocabulary_size)
        model = DeepDTA(config)
        label = f"fold_{fold}" if split == "official_setting1" else "single"
        output = root / "outputs/stage5/formal" / split / model_name / f"seed_{seed}" / label
        training = train_model(model, loaders["train"], loaders["validation"], training_config, output, device=device)
        vy, vp, vi = predict_model(model, loaders["validation"], device=device)
        ty, tp, ti = predict_model(model, loaders["test"], device=device)
        validation_frames.append(_prediction_frame(vy, vp, vi))
        test_frames.append(_prediction_frame(ty, tp, ti))
        records.append({"fold": fold, "best_epoch": training["best_epoch"], "training_seconds": training["elapsed_seconds"]})
    validation = pd.concat(validation_frames, ignore_index=True)
    if split == "official_setting1":
        test = pd.concat(test_frames).groupby(["sample_index", "y_true"], as_index=False).y_pred.mean()
    else:
        test = test_frames[0]
    base = root / "outputs/stage5/formal" / split / model_name / f"seed_{seed}"
    validation.to_csv(base / "validation_predictions.csv", index=False)
    test.to_csv(base / "test_predictions.csv", index=False)
    result = {"split": split, "model": model_name, "seed": seed, "metrics": regression_metrics(test.y_true, test.y_pred),
              "validation_metrics": regression_metrics(validation.y_true, validation.y_pred), "folds": records,
              "parameter_count": model.parameter_count, "total_training_seconds": sum(float(x["training_seconds"]) for x in records),
              "test_used_for_selection": False, "source_sample_sha256": frozen.sample_sha256, "device": str(device)}
    _write_json(base / "summary.json", result)
    print(f"formal {split} {model_name} seed={seed} RMSE={result['metrics']['rmse']:.6f}", flush=True)
    return result


def run_formal(root: Path) -> None:
    protocol = _load_protocol(root)
    selected_path = root / "outputs/stage5/selection/selected_models.json"
    if not selected_path.exists():
        raise FileNotFoundError("Run validation selection before formal testing")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    results = []
    for split in SPLITS:
        model_name = selected[split]["model"]
        for seed in protocol["seeds"]:
            results.append(_formal_deep(root, split, model_name, int(seed)))
    _write_json(root / "outputs/stage5/formal/deepdta_runs.json", results)


def run_baselines(root: Path) -> None:
    protocol = _load_protocol(root)
    frozen_reference = load_frozen_split(root, "random")
    features = build_feature_matrix(frozen_reference.table, FeatureConfig())
    hgb_params = yaml.safe_load((root / "configs/stage5/hist_gradient_boosting.yaml").read_text(encoding="utf-8"))
    records = []
    for split in SPLITS:
        folds = range(5) if split == "official_setting1" else (0,)
        for model_name in ("Ridge", "HistGradientBoosting"):
            seeds = protocol["seeds"] if model_name == "Ridge" else [hgb_params["random_state"]]
            for seed in seeds:
                frames, runtime = [], 0.0
                for fold in folds:
                    frozen = load_frozen_split(root, split, fold=fold)
                    train, test = frozen.partitions["train"], frozen.partitions["test"]
                    started = time.perf_counter()
                    if model_name == "Ridge":
                        model = RidgeAffinityRegressor(alpha=10.0)
                    else:
                        model = HistGradientBoostingAffinityRegressor(**hgb_params)
                    model.fit(features[train], frozen.table.iloc[train].pkd.to_numpy())
                    prediction = model.predict(features[test])
                    runtime += time.perf_counter() - started
                    frames.append(_prediction_frame(frozen.table.iloc[test].pkd.to_numpy(), prediction, test))
                if split == "official_setting1":
                    frame = pd.concat(frames).groupby(["sample_index", "y_true"], as_index=False).y_pred.mean()
                else:
                    frame = frames[0]
                output = root / "outputs/stage5/formal" / split / model_name / f"seed_{seed}"
                output.mkdir(parents=True, exist_ok=True)
                frame.to_csv(output / "test_predictions.csv", index=False)
                record = {"split": split, "model": model_name, "seed": int(seed), "metrics": regression_metrics(frame.y_true, frame.y_pred),
                          "runtime_seconds": runtime, "feature_dimension": features.shape[1], "source_sample_sha256": frozen.sample_sha256}
                _write_json(output / "summary.json", record)
                records.append(record)
                print(f"baseline {split} {model_name} seed={seed} RMSE={record['metrics']['rmse']:.6f}", flush=True)
    _write_json(root / "outputs/stage5/formal/baseline_runs.json", records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "formal", "baselines"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    {"select": select_candidates, "formal": run_formal, "baselines": run_baselines}[args.action](args.project_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
