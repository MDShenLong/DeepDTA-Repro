"""Stage-6 validation selection and frozen GraphDTA/scaffold experiments."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from deepdta_repro.baselines import DummyMeanRegressor, HistGradientBoostingAffinityRegressor, RidgeAffinityRegressor
from deepdta_repro.dataset import AffinityDataset, create_dataloader, load_encoders, load_frozen_split
from deepdta_repro.features import FeatureConfig, build_feature_matrix
from deepdta_repro.graph_dataset import GraphAffinityDataset, create_graph_dataloader
from deepdta_repro.graph_models import GraphDTA, load_graph_model_config
from deepdta_repro.graph_training import load_graph_training_config, predict_graph_model, train_graph_model
from deepdta_repro.metrics import regression_metrics
from deepdta_repro.models import DeepDTA, load_model_config
from deepdta_repro.molecular_graph import (ATOM_FEATURE_DIM, BOND_FEATURE_DIM, load_graph_cache,
                                          save_graph_cache, smiles_to_graph)
from deepdta_repro.training import load_training_config, predict_model, select_device, train_model

SPLITS = ("official_setting1", "random", "cold_drug", "cold_protein", "scaffold")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def protocol(root: Path) -> dict:
    value = yaml.safe_load((root / "configs/stage6/protocol.yaml").read_text(encoding="utf-8"))
    if value["seeds"] != [2025, 3407, 7919] or value["test_policy"] != "evaluate_only_after_validation_selection":
        raise ValueError("Stage-6 protocol does not match preregistration")
    return value


def graph_cache(root: Path):
    frozen = load_frozen_split(root, "random")
    path = root / "outputs/stage6/cache/molecular_graphs.pt"
    if path.exists():
        return load_graph_cache(path, source_sample_sha256=frozen.sample_sha256)[0]
    graphs = {smiles: smiles_to_graph(smiles) for smiles in frozen.table.canonical_smiles.astype(str).unique()}
    save_graph_cache(path, graphs, source_sample_sha256=frozen.sample_sha256)
    return graphs


def graph_loaders(root: Path, split: str, fold: int, graphs, *, batch_size: int, seed: int,
                  partitions: tuple[str, ...]):
    frozen = load_frozen_split(root, split, fold=fold)
    protein = load_encoders(root)[1]
    loaders = {name: create_graph_dataloader(GraphAffinityDataset(frozen.table, frozen.partitions[name], graphs, protein),
                                              batch_size=batch_size, shuffle=name == "train", seed=seed)
               for name in partitions}
    return frozen, protein, loaders


def frame(truth, prediction, indices) -> pd.DataFrame:
    return pd.DataFrame({"sample_index": indices, "y_true": truth, "y_pred": prediction})


def graph_candidate(root: Path, split: str, candidate: str, graphs) -> dict:
    summary_path = root / "outputs/stage6/selection/graphdta" / split / candidate / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    train_config = load_graph_training_config(root / "configs/stage6/graph_training.yaml")
    folds = range(5) if split == "official_setting1" else (0,)
    frames, records = [], []
    for fold in folds:
        frozen, protein, loaders = graph_loaders(root, split, fold, graphs, batch_size=train_config.batch_size,
                                                  seed=train_config.seed, partitions=("train", "validation"))
        config = load_graph_model_config(root / f"configs/stage6/{candidate}.yaml",
                                         atom_feature_dim=ATOM_FEATURE_DIM, bond_feature_dim=BOND_FEATURE_DIM,
                                         protein_vocab_size=protein.vocabulary_size)
        model = GraphDTA(config); label = f"fold_{fold}" if split == "official_setting1" else "single"
        output = summary_path.parent / label
        training = train_graph_model(model, loaders["train"], loaders["validation"], train_config,
                                     output, device=select_device())
        truth, prediction, indices = predict_graph_model(model, loaders["validation"], device=select_device())
        prediction_frame = frame(truth, prediction, indices); prediction_frame.to_csv(output / "validation_predictions.csv", index=False)
        frames.append(prediction_frame); records.append({"fold": fold, "best_epoch": training["best_epoch"],
                                                          "training_seconds": training["elapsed_seconds"],
                                                          "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"]})
    combined = pd.concat(frames, ignore_index=True)
    result = {"split": split, "candidate": candidate, "validation_metrics": regression_metrics(combined.y_true, combined.y_pred),
              "parameter_count": model.parameter_count, "folds": records, "test_accessed": False}
    write_json(summary_path, result); print("candidate", split, candidate, result["validation_metrics"]["rmse"], flush=True)
    return result


def deep_scaffold_candidate(root: Path, name: str) -> dict:
    summary_path = root / "outputs/stage6/selection/deepdta/scaffold" / name / "summary.json"
    if summary_path.exists(): return json.loads(summary_path.read_text(encoding="utf-8"))
    frozen = load_frozen_split(root, "scaffold"); smiles, protein = load_encoders(root)
    model_path = root / ("configs/models/deepdta.yaml" if name == "tiny" else "configs/stage5/medium_model.yaml")
    training_path = root / ("configs/experiments/base.yaml" if name == "tiny" else "configs/stage5/medium_training.yaml")
    training_config = load_training_config(training_path)
    loaders = {part: create_dataloader(AffinityDataset(frozen.table, frozen.partitions[part], smiles, protein),
                                        batch_size=training_config.batch_size, shuffle=part == "train", seed=2025)
               for part in ("train", "validation")}
    model = DeepDTA(load_model_config(model_path, smiles_vocab_size=smiles.vocabulary_size,
                                      protein_vocab_size=protein.vocabulary_size))
    output = summary_path.parent / "single"
    training = train_model(model, loaders["train"], loaders["validation"], training_config, output, device=select_device())
    truth, prediction, indices = predict_model(model, loaders["validation"], device=select_device())
    frame(truth, prediction, indices).to_csv(output / "validation_predictions.csv", index=False)
    result = {"model": name, "validation_metrics": regression_metrics(truth, prediction),
              "parameter_count": model.parameter_count, "best_epoch": training["best_epoch"],
              "training_seconds": training["elapsed_seconds"], "test_accessed": False}
    write_json(summary_path, result); return result


def select(root: Path) -> None:
    graphs = graph_cache(root); selected = {}; candidates = []
    for split in SPLITS:
        records = [graph_candidate(root, split, name, graphs) for name in protocol(root)["graph_candidates"]]
        candidates.extend(records); winner = min(records, key=lambda x: (x["validation_metrics"]["rmse"], x["validation_metrics"]["mae"]))
        selected[split] = {"candidate": winner["candidate"], "validation_metrics": winner["validation_metrics"],
                           "selection_rule": "minimum validation RMSE; MAE tie-break", "test_accessed": False}
    deep_records = [deep_scaffold_candidate(root, name) for name in ("tiny", "medium")]
    deep_winner = min(deep_records, key=lambda x: (x["validation_metrics"]["rmse"], x["validation_metrics"]["mae"]))
    write_json(root / "outputs/stage6/selection/graph_candidate_results.json", candidates)
    write_json(root / "outputs/stage6/selection/selected_graph_models.json", selected)
    write_json(root / "outputs/stage6/selection/scaffold_deep_candidates.json", deep_records)
    write_json(root / "outputs/stage6/selection/selected_scaffold_deep.json", deep_winner)
    print("selected", json.dumps({key: value["candidate"] for key, value in selected.items()}),
          "scaffold_deep", deep_winner["model"], flush=True)


def formal_graph(root: Path, split: str, candidate: str, seed: int, graphs) -> dict:
    train_config = replace(load_graph_training_config(root / "configs/stage6/graph_training.yaml"), seed=seed)
    folds = range(5) if split == "official_setting1" else (0,); tests, validations, records = [], [], []
    device = select_device()
    for fold in folds:
        frozen, protein, loaders = graph_loaders(root, split, fold, graphs, batch_size=train_config.batch_size,
                                                  seed=seed, partitions=("train", "validation", "test"))
        config = load_graph_model_config(root / f"configs/stage6/{candidate}.yaml", atom_feature_dim=ATOM_FEATURE_DIM,
                                         bond_feature_dim=BOND_FEATURE_DIM, protein_vocab_size=protein.vocabulary_size)
        model = GraphDTA(config); label = f"fold_{fold}" if split == "official_setting1" else "single"
        output = root / "outputs/stage6/formal" / split / "GraphDTA" / f"seed_{seed}" / label
        training = train_graph_model(model, loaders["train"], loaders["validation"], train_config, output, device=device)
        vy, vp, vi = predict_graph_model(model, loaders["validation"], device=device)
        ty, tp, ti = predict_graph_model(model, loaders["test"], device=device)
        validations.append(frame(vy, vp, vi)); tests.append(frame(ty, tp, ti))
        records.append({"fold": fold, "best_epoch": training["best_epoch"], "training_seconds": training["elapsed_seconds"],
                        "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"]})
    validation = pd.concat(validations, ignore_index=True)
    test = pd.concat(tests).groupby(["sample_index", "y_true"], as_index=False).y_pred.mean() if split == "official_setting1" else tests[0]
    base = root / "outputs/stage6/formal" / split / "GraphDTA" / f"seed_{seed}"
    validation.to_csv(base / "validation_predictions.csv", index=False); test.to_csv(base / "test_predictions.csv", index=False)
    result = {"split": split, "model": "GraphDTA", "candidate": candidate, "seed": seed,
              "metrics": regression_metrics(test.y_true, test.y_pred), "validation_metrics": regression_metrics(validation.y_true, validation.y_pred),
              "parameter_count": model.parameter_count, "folds": records,
              "training_seconds": sum(x["training_seconds"] for x in records),
              "peak_gpu_memory_bytes": max(x["peak_gpu_memory_bytes"] for x in records),
              "source_sample_sha256": frozen.sample_sha256, "test_used_for_selection": False}
    write_json(base / "summary.json", result); print("formal", split, seed, result["metrics"]["rmse"], flush=True); return result


def formal_deep_scaffold(root: Path, name: str, seed: int) -> dict:
    frozen = load_frozen_split(root, "scaffold"); smiles, protein = load_encoders(root)
    model_path = root / ("configs/models/deepdta.yaml" if name == "tiny" else "configs/stage5/medium_model.yaml")
    train_path = root / ("configs/experiments/base.yaml" if name == "tiny" else "configs/stage5/medium_training.yaml")
    train_config = replace(load_training_config(train_path), seed=seed)
    loaders = {part: create_dataloader(AffinityDataset(frozen.table, frozen.partitions[part], smiles, protein),
                                        batch_size=train_config.batch_size, shuffle=part == "train", seed=seed)
               for part in ("train", "validation", "test")}
    model = DeepDTA(load_model_config(model_path, smiles_vocab_size=smiles.vocabulary_size, protein_vocab_size=protein.vocabulary_size))
    output = root / "outputs/stage6/formal/scaffold/DeepDTA" / f"seed_{seed}"
    training = train_model(model, loaders["train"], loaders["validation"], train_config, output, device=select_device())
    vy, vp, vi = predict_model(model, loaders["validation"], device=select_device()); ty, tp, ti = predict_model(model, loaders["test"], device=select_device())
    frame(vy, vp, vi).to_csv(output / "validation_predictions.csv", index=False); test = frame(ty, tp, ti); test.to_csv(output / "test_predictions.csv", index=False)
    result = {"split": "scaffold", "model": f"DeepDTA-{name}", "seed": seed, "metrics": regression_metrics(ty, tp),
              "parameter_count": model.parameter_count, "best_epoch": training["best_epoch"],
              "training_seconds": training["elapsed_seconds"], "test_used_for_selection": False}
    write_json(output / "summary.json", result); return result


def scaffold_baselines(root: Path) -> list[dict]:
    frozen = load_frozen_split(root, "scaffold"); features = build_feature_matrix(frozen.table, FeatureConfig())
    train, test = frozen.partitions["train"], frozen.partitions["test"]
    truth = frozen.table.iloc[test].pkd.to_numpy(); labels = frozen.table.iloc[train].pkd.to_numpy(); records = []
    models = {"Dummy": DummyMeanRegressor().fit(labels), "Ridge": RidgeAffinityRegressor(alpha=10).fit(features[train], labels),
              "HistGradientBoosting": HistGradientBoostingAffinityRegressor().fit(features[train], labels)}
    for name, model in models.items():
        prediction = model.predict(len(test)) if name == "Dummy" else model.predict(features[test])
        output = root / "outputs/stage6/formal/scaffold" / name; output.mkdir(parents=True, exist_ok=True)
        frame(truth, prediction, test).to_csv(output / "test_predictions.csv", index=False)
        record = {"split": "scaffold", "model": name, "metrics": regression_metrics(truth, prediction)}
        write_json(output / "summary.json", record); records.append(record)
    return records


def formal(root: Path) -> None:
    selected_path = root / "outputs/stage6/selection/selected_graph_models.json"
    if not selected_path.exists(): raise FileNotFoundError("Run stage-6 validation selection first")
    selected = json.loads(selected_path.read_text(encoding="utf-8")); graphs = graph_cache(root); results = []
    for split in SPLITS:
        for seed in protocol(root)["seeds"]:
            results.append(formal_graph(root, split, selected[split]["candidate"], seed, graphs))
    deep = json.loads((root / "outputs/stage6/selection/selected_scaffold_deep.json").read_text(encoding="utf-8"))
    deep_results = [formal_deep_scaffold(root, deep["model"], seed) for seed in protocol(root)["seeds"]]
    baseline_results = scaffold_baselines(root)
    write_json(root / "outputs/stage6/formal/graphdta_runs.json", results)
    write_json(root / "outputs/stage6/formal/scaffold_reference_runs.json", deep_results + baseline_results)


def smoke(root: Path) -> None:
    graphs = graph_cache(root); frozen, protein, loaders = graph_loaders(root, "random", 0, graphs, batch_size=16, seed=2025,
                                                                        partitions=("train", "validation"))
    # Restrict only the smoke loaders; formal code always reads complete frozen indices.
    train = GraphAffinityDataset(frozen.table, frozen.partitions["train"][:64], graphs, protein)
    validation = GraphAffinityDataset(frozen.table, frozen.partitions["validation"][:32], graphs, protein)
    loaders = {"train": create_graph_dataloader(train, batch_size=16, shuffle=True, seed=2025),
               "validation": create_graph_dataloader(validation, batch_size=16, shuffle=False, seed=2025)}
    config = load_graph_model_config(root / "configs/stage6/gcn24_mean.yaml", atom_feature_dim=ATOM_FEATURE_DIM,
                                     bond_feature_dim=BOND_FEATURE_DIM, protein_vocab_size=protein.vocabulary_size)
    training = replace(load_graph_training_config(root / "configs/stage6/graph_training.yaml"), max_epochs=2, early_stopping_patience=2)
    result = train_graph_model(GraphDTA(config), loaders["train"], loaders["validation"], training,
                               root / "outputs/stage6/smoke", device=select_device())
    write_json(root / "outputs/stage6/smoke/summary.json", result); print("smoke complete", result["history"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("smoke", "select", "formal"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1]); args = parser.parse_args()
    {"smoke": smoke, "select": select, "formal": formal}[args.action](args.project_root); return 0


if __name__ == "__main__": raise SystemExit(main())
