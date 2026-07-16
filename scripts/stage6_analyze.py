"""Stage-6 paired model, scaffold, chemical-similarity, and error analysis."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from deepdta_repro.dataset import load_frozen_split
from deepdta_repro.diagnostics import attach_prediction_diagnostics, grouped_error_summary
from deepdta_repro.metrics import regression_metrics
from deepdta_repro.molecular_graph import scaffold_id
from deepdta_repro.robustness import bootstrap_metrics, fit_linear_calibrator, paired_bootstrap_difference

OUT = ROOT / "outputs/stage6/analysis"
SPLITS = ("official_setting1", "random", "cold_drug", "cold_protein", "scaffold")
SEEDS = (2025, 3407, 7919)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_ensemble(paths: list[Path], frozen) -> pd.DataFrame:
    frames = [pd.read_csv(path).sort_values("sample_index").reset_index(drop=True) for path in paths]
    indices = frames[0].sample_index.to_numpy(dtype=np.int64)
    if any(not np.array_equal(indices, item.sample_index.to_numpy(dtype=np.int64)) for item in frames[1:]):
        raise ValueError("Ensemble prediction indices differ")
    return pd.DataFrame({"sample_index": indices, "y_true": frozen.table.iloc[indices].pkd.to_numpy(dtype=float),
                         "y_pred": np.mean([item.y_pred.to_numpy() for item in frames], axis=0)})


def graph_predictions(split: str, frozen, partition: str = "test") -> pd.DataFrame:
    return read_ensemble([ROOT / "outputs/stage6/formal" / split / "GraphDTA" / f"seed_{seed}" /
                          f"{partition}_predictions.csv" for seed in SEEDS], frozen)


def deep_predictions(split: str, frozen, partition: str = "test") -> pd.DataFrame:
    if split == "scaffold":
        paths = [ROOT / "outputs/stage6/formal/scaffold/DeepDTA" / f"seed_{seed}" /
                 f"{partition}_predictions.csv" for seed in SEEDS]
    else:
        selected = json.loads((ROOT / "outputs/stage5/selection/selected_models.json").read_text(encoding="utf-8"))
        model = selected[split]["model"]
        paths = [ROOT / "outputs/stage5/formal" / split / model / f"seed_{seed}" /
                 f"{partition}_predictions.csv" for seed in SEEDS]
    return read_ensemble(paths, frozen)


def single_prediction(split: str, model: str, frozen) -> pd.DataFrame:
    if split == "scaffold": path = ROOT / "outputs/stage6/formal/scaffold" / model / "test_predictions.csv"
    else: path = ROOT / "outputs/stage5/formal" / split / model / "seed_2025/test_predictions.csv"
    value = pd.read_csv(path).sort_values("sample_index").reset_index(drop=True)
    indices = value.sample_index.to_numpy(dtype=np.int64)
    value["y_true"] = frozen.table.iloc[indices].pkd.to_numpy(dtype=float)
    return value


def molecule_records(table: pd.DataFrame) -> pd.DataFrame:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    rows = []
    for row in table[["drug_id", "canonical_smiles"]].drop_duplicates().itertuples():
        molecule = Chem.MolFromSmiles(row.canonical_smiles)
        rows.append({"drug_id": row.drug_id, "canonical_smiles": row.canonical_smiles,
                     "scaffold_id": scaffold_id(row.canonical_smiles), "atom_count": molecule.GetNumAtoms(),
                     "bond_count": molecule.GetNumBonds(), "aromatic_ring_count": rdMolDescriptors.CalcNumAromaticRings(molecule),
                     "fingerprint": generator.GetFingerprint(molecule)})
    return pd.DataFrame(rows)


def add_train_similarity(molecules: pd.DataFrame, train_drugs: set[str], test_drugs: set[str]) -> dict[str, float]:
    train_fingerprints = molecules[molecules.drug_id.isin(train_drugs)].fingerprint.tolist()
    result = {}
    for row in molecules[molecules.drug_id.isin(test_drugs)].itertuples():
        similarities = DataStructs.BulkTanimotoSimilarity(row.fingerprint, train_fingerprints)
        result[row.drug_id] = float(max(similarities)) if similarities else 0.0
    return result


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    graph_runs = json.loads((ROOT / "outputs/stage6/formal/graphdta_runs.json").read_text(encoding="utf-8"))
    seed_rows = [{"split": item["split"], "seed": item["seed"], "candidate": item["candidate"],
                  "parameter_count": item["parameter_count"], "training_seconds": item["training_seconds"],
                  "peak_gpu_memory_bytes": item["peak_gpu_memory_bytes"],
                  "best_epoch_mean": np.mean([fold["best_epoch"] for fold in item["folds"]]), **item["metrics"]}
                 for item in graph_runs]
    seed_frame = pd.DataFrame(seed_rows); seed_frame.to_csv(OUT / "graphdta_seed_metrics.csv", index=False)
    seed_summary = []
    for split, group in seed_frame.groupby("split"):
        for metric in ("rmse", "mae", "r2", "pearson", "spearman", "ci"):
            values = group[metric].astype(float)
            seed_summary.append({"split": split, "metric": metric, "mean": values.mean(), "std": values.std(ddof=1),
                                 "min": values.min(), "max": values.max()})
    pd.DataFrame(seed_summary).to_csv(OUT / "graphdta_seed_summary.csv", index=False)

    old_stage5_hash = "f82311a767ff0dc0c60bfea5581ea5e11d8ed40abb3360ea2db855ebb93a8fb7"
    from deepdta_repro.data_download import sha256_file
    if sha256_file(ROOT / "outputs/stage5/analysis/ensemble_and_baseline_metrics.csv") != old_stage5_hash:
        raise ValueError("Stage-5 results changed")

    metrics_rows, paired, bootstraps, calibration, extreme, diagnostic_parts, difference_parts = [], {}, {}, {}, [], [], []
    molecules = molecule_records(load_frozen_split(ROOT, "random").table)
    for split in SPLITS:
        frozen = load_frozen_split(ROOT, split)
        graph = graph_predictions(split, frozen); deep = deep_predictions(split, frozen)
        hgb = single_prediction(split, "HistGradientBoosting", frozen)
        ridge = single_prediction(split, "Ridge", frozen)
        train_indices, test_indices = frozen.partitions["train"], graph.sample_index.to_numpy(dtype=np.int64)
        train_truth = frozen.table.iloc[train_indices].pkd.to_numpy(dtype=float)
        dummy_prediction = np.full(len(test_indices), train_truth.mean())
        models = {"Dummy": dummy_prediction, "Ridge": ridge.y_pred.to_numpy(), "HistGradientBoosting": hgb.y_pred.to_numpy(),
                  "DeepDTA": deep.y_pred.to_numpy(), "GraphDTA": graph.y_pred.to_numpy()}
        truth = frozen.table.iloc[test_indices].pkd.to_numpy(dtype=float)
        bootstraps[split] = {}; paired[split] = {}
        for name, prediction in models.items():
            metrics = regression_metrics(truth, prediction)
            metrics_rows.append({"split": split, "model": name, **metrics,
                                 "rmse_improvement_vs_dummy": regression_metrics(truth, dummy_prediction)["rmse"] - metrics["rmse"]})
            bootstraps[split][name] = bootstrap_metrics(truth, prediction, seed=6106, resamples=500)
            diagnostic = attach_prediction_diagnostics(frozen.table, test_indices, prediction, train_indices)
            diagnostic["split"], diagnostic["model"] = split, name; diagnostic_parts.append(diagnostic)
            ordered = diagnostic.squared_error.sort_values(ascending=False)
            extreme.append({"split": split, "model": name, "top_5_percent_squared_error_share":
                            float(ordered.iloc[:max(1, int(np.ceil(len(ordered) * .05)))].sum() / ordered.sum()),
                            "absolute_error_over_2_count": int((diagnostic.absolute_error > 2).sum()),
                            "prediction_mean": float(np.mean(prediction)), "prediction_std": float(np.std(prediction))})
        paired[split]["GraphDTA_minus_DeepDTA"] = paired_bootstrap_difference(truth, models["GraphDTA"], models["DeepDTA"], seed=6106, resamples=500)
        paired[split]["GraphDTA_minus_HGB"] = paired_bootstrap_difference(truth, models["GraphDTA"], models["HistGradientBoosting"], seed=6106, resamples=500)

        graph_validation = graph_predictions(split, frozen, partition="validation")
        calibrator = fit_linear_calibrator(graph_validation.y_true, graph_validation.y_pred)
        calibrated = calibrator.predict(models["GraphDTA"])
        calibration[split] = {"slope": calibrator.slope, "intercept": calibrator.intercept,
                              "fit_partition": "validation", "test_used_for_fit": False,
                              "truth_mean": float(np.mean(truth)), "truth_std": float(np.std(truth)),
                              "prediction_mean": float(np.mean(models["GraphDTA"])), "prediction_std": float(np.std(models["GraphDTA"])),
                              "before": regression_metrics(truth, models["GraphDTA"]), "after": regression_metrics(truth, calibrated)}

        test_table = frozen.table.iloc[test_indices]
        train_drugs, test_drugs = set(frozen.table.iloc[train_indices].drug_id), set(test_table.drug_id)
        similarity = add_train_similarity(molecules, train_drugs, test_drugs)
        difference = pd.DataFrame({"sample_index": test_indices, "sample_id": test_table.sample_id.to_numpy(),
                                   "drug_id": test_table.drug_id.to_numpy(), "protein_id": test_table.protein_id.to_numpy(),
                                   "pkd": truth, "GraphDTA_prediction": models["GraphDTA"], "DeepDTA_prediction": models["DeepDTA"],
                                   "HGB_prediction": models["HistGradientBoosting"]})
        difference["GraphDTA_minus_DeepDTA_absolute_error"] = np.abs(truth - models["GraphDTA"]) - np.abs(truth - models["DeepDTA"])
        difference["GraphDTA_minus_HGB_absolute_error"] = np.abs(truth - models["GraphDTA"]) - np.abs(truth - models["HistGradientBoosting"])
        difference["max_train_morgan_tanimoto"] = difference.drug_id.map(similarity).fillna(1.0)
        descriptors = molecules.drop(columns="fingerprint")
        difference = difference.merge(descriptors, on="drug_id", how="left")
        difference["split"] = split; difference_parts.append(difference)

    metrics = pd.DataFrame(metrics_rows); metrics.to_csv(OUT / "model_comparison.csv", index=False)
    write_json(OUT / "bootstrap_intervals.json", bootstraps); write_json(OUT / "paired_differences.json", paired)
    write_json(OUT / "graphdta_calibration.json", calibration); pd.DataFrame(extreme).to_csv(OUT / "extreme_error_summary.csv", index=False)
    diagnostics = pd.concat(diagnostic_parts, ignore_index=True); differences = pd.concat(difference_parts, ignore_index=True)
    differences.to_csv(OUT / "representation_prediction_differences.csv", index=False)
    differences.sort_values("GraphDTA_minus_DeepDTA_absolute_error").groupby("split", group_keys=False).head(20).to_csv(OUT / "graphdta_largest_improvements.csv", index=False)
    differences.sort_values("GraphDTA_minus_DeepDTA_absolute_error", ascending=False).groupby("split", group_keys=False).head(20).to_csv(OUT / "graphdta_largest_degradations.csv", index=False)

    grouped_rows = []
    for (split, model), values in diagnostics.groupby(["split", "model"]):
        for column in ("pkd_quantile_bin", "drug_id", "protein_sequence_group_id"):
            summary = grouped_error_summary(values, column); summary.insert(0, "factor", column)
            summary.insert(0, "model", model); summary.insert(0, "split", split); grouped_rows.append(summary)
    pd.concat(grouped_rows, ignore_index=True).to_csv(OUT / "grouped_errors.csv", index=False)

    drug_errors = differences.groupby(["split", "drug_id", "scaffold_id"], as_index=False).agg(
        sample_count=("sample_index", "size"), graphdta_rmse=("GraphDTA_prediction", lambda p: 0.0),
        graph_minus_deep_mae=("GraphDTA_minus_DeepDTA_absolute_error", "mean"),
        graph_minus_hgb_mae=("GraphDTA_minus_HGB_absolute_error", "mean"),
        max_train_morgan_tanimoto=("max_train_morgan_tanimoto", "first"), atom_count=("atom_count", "first"),
        bond_count=("bond_count", "first"), aromatic_ring_count=("aromatic_ring_count", "first"))
    # Compute drug RMSE explicitly because groupby aggregation needs paired truth/prediction.
    rmse_map = differences.groupby(["split", "drug_id"]).apply(
        lambda x: float(np.sqrt(np.mean((x.pkd - x.GraphDTA_prediction) ** 2))), include_groups=False)
    drug_errors["graphdta_rmse"] = [rmse_map.loc[(row.split, row.drug_id)] for row in drug_errors.itertuples()]
    drug_errors.to_csv(OUT / "drug_level_errors_and_similarity.csv", index=False)

    # Default-style figures.
    pivot = metrics.pivot(index="split", columns="model", values="rmse")
    pivot.plot(kind="bar", figsize=(10, 5)); plt.ylabel("RMSE"); plt.tight_layout(); plt.savefig(OUT / "split_model_rmse.png"); plt.close()
    seed_frame.boxplot(column="rmse", by="split", figsize=(9, 5)); plt.suptitle(""); plt.title("GraphDTA seed RMSE")
    plt.tight_layout(); plt.savefig(OUT / "graphdta_seed_rmse.png"); plt.close()
    focus = differences[differences.split.isin(["cold_drug", "scaffold"])]
    for split, part in focus.groupby("split"):
        plt.scatter(part.max_train_morgan_tanimoto, np.abs(part.pkd - part.GraphDTA_prediction), s=7, label=split)
    plt.xlabel("Maximum train-drug Morgan Tanimoto"); plt.ylabel("GraphDTA absolute error"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "similarity_vs_error.png"); plt.close()
    per_drug = drug_errors[drug_errors.split.isin(["cold_drug", "scaffold"])]
    plt.scatter(per_drug.max_train_morgan_tanimoto, per_drug.graph_minus_deep_mae)
    plt.axhline(0); plt.xlabel("Maximum train-drug Morgan Tanimoto"); plt.ylabel("GraphDTA - DeepDTA MAE")
    plt.tight_layout(); plt.savefig(OUT / "similarity_vs_representation_gain.png"); plt.close()
    print("Stage-6 analysis written to", OUT)
    return 0


if __name__ == "__main__": raise SystemExit(main())
