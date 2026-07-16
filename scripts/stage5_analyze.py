"""Aggregate stage-5 predictions into uncertainty, calibration, and error diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deepdta_repro.dataset import load_frozen_split
from deepdta_repro.diagnostics import attach_prediction_diagnostics, distribution_summary, grouped_error_summary
from deepdta_repro.metrics import regression_metrics
from deepdta_repro.robustness import bootstrap_metrics, fit_linear_calibrator, paired_bootstrap_difference

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage5/analysis"
SPLITS = ("official_setting1", "random", "cold_drug", "cold_protein")
SEEDS = (2025, 3407, 7919)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prediction_path(split: str, model: str, seed: int, partition: str = "test") -> Path:
    return ROOT / "outputs/stage5/formal" / split / model / f"seed_{seed}" / f"{partition}_predictions.csv"


def ensemble(split: str, model: str, seeds: tuple[int, ...] = SEEDS, partition: str = "test") -> pd.DataFrame:
    frames = [pd.read_csv(prediction_path(split, model, seed, partition)) for seed in seeds]
    reference = frames[0][["sample_index", "y_true"]].sort_values("sample_index").reset_index(drop=True)
    predictions = []
    for frame in frames:
        aligned = frame.sort_values("sample_index").reset_index(drop=True)
        if not reference.equals(aligned[["sample_index", "y_true"]]):
            raise ValueError(f"Prediction alignment mismatch: {split}/{model}/{seed}/{partition}")
        predictions.append(aligned.y_pred.to_numpy())
    reference["y_pred"] = np.mean(predictions, axis=0)
    return reference


def selected_models() -> dict[str, str]:
    value = json.loads((ROOT / "outputs/stage5/selection/selected_models.json").read_text(encoding="utf-8"))
    return {split: record["model"] for split, record in value.items()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    selected = selected_models()
    run_records = json.loads((ROOT / "outputs/stage5/formal/deepdta_runs.json").read_text(encoding="utf-8"))
    seed_rows = []
    for record in run_records:
        seed_rows.append({"split": record["split"], "model": f"DeepDTA-{record['model']}", "seed": record["seed"],
                          "best_epoch_mean": float(np.mean([x["best_epoch"] for x in record["folds"]])),
                          "training_seconds": record["total_training_seconds"], "parameter_count": record["parameter_count"], **record["metrics"]})
    seed_frame = pd.DataFrame(seed_rows)
    seed_frame.to_csv(OUT / "deepdta_seed_metrics.csv", index=False)
    summaries = []
    for (split, model), group in seed_frame.groupby(["split", "model"]):
        for metric in ("rmse", "mae", "r2", "pearson", "spearman", "ci"):
            values = group[metric].astype(float)
            summaries.append({"split": split, "model": model, "metric": metric, "mean": values.mean(),
                              "std": values.std(ddof=1), "min": values.min(), "max": values.max()})
    pd.DataFrame(summaries).to_csv(OUT / "deepdta_seed_summary.csv", index=False)

    bootstrap_path = OUT / "bootstrap_intervals.json"
    paired_path = OUT / "paired_deepdta_minus_ridge.json"
    bootstrap_output = json.loads(bootstrap_path.read_text(encoding="utf-8")) if bootstrap_path.exists() else {}
    paired_output = json.loads(paired_path.read_text(encoding="utf-8")) if paired_path.exists() else {}
    metric_rows = []
    diagnostic_frames = []
    composition = {}
    for split in SPLITS:
        frozen = load_frozen_split(ROOT, split, fold=0)
        deep_name = selected[split]
        predictions = {
            f"DeepDTA-{deep_name}-ensemble": ensemble(split, deep_name),
            "Ridge": pd.read_csv(prediction_path(split, "Ridge", 2025)),
            "HistGradientBoosting": pd.read_csv(prediction_path(split, "HistGradientBoosting", 2025)),
        }
        for frame in predictions.values():
            indices = frame.sample_index.to_numpy(dtype=np.int64)
            frame["y_true"] = frozen.table.iloc[indices].pkd.to_numpy(dtype=np.float64)
        bootstrap_output.setdefault(split, {})
        for model, frame in predictions.items():
            metrics = regression_metrics(frame.y_true, frame.y_pred)
            metric_rows.append({"split": split, "model": model, **metrics})
            if model not in bootstrap_output[split]:
                bootstrap_output[split][model] = bootstrap_metrics(frame.y_true, frame.y_pred, seed=5105, resamples=500)
        deep = predictions[f"DeepDTA-{deep_name}-ensemble"]
        ridge = predictions["Ridge"].sort_values("sample_index").reset_index(drop=True)
        deep = deep.sort_values("sample_index").reset_index(drop=True)
        if not np.array_equal(deep.sample_index, ridge.sample_index) or not np.array_equal(deep.y_true, ridge.y_true):
            raise ValueError(f"Deep/Ridge test samples differ for {split}")
        if split not in paired_output:
            paired_output[split] = paired_bootstrap_difference(deep.y_true, deep.y_pred, ridge.y_pred, seed=5105, resamples=500)

        test_indices = deep.sample_index.to_numpy(dtype=np.int64)
        train_indices = frozen.partitions["train"]
        if split == "official_setting1":
            train_indices = np.union1d(train_indices, frozen.partitions["validation"])
        composition[split] = {
            "train_pkd": distribution_summary(frozen.table.iloc[train_indices].pkd),
            "test_pkd": distribution_summary(frozen.table.iloc[test_indices].pkd),
            "test_drugs": int(frozen.table.iloc[test_indices].drug_id.nunique()),
            "test_protein_ids": int(frozen.table.iloc[test_indices].protein_id.nunique()),
            "test_unique_sequences": int(frozen.table.iloc[test_indices].protein_sequence_group_id.nunique()),
            "test_smiles_length": distribution_summary(frozen.table.iloc[test_indices].canonical_smiles.str.len()),
            "test_protein_length": distribution_summary(frozen.table.iloc[test_indices].protein_sequence.str.len()),
            "test_samples_per_drug": distribution_summary(frozen.table.iloc[test_indices].groupby("drug_id").size()),
            "test_samples_per_protein_sequence_group": distribution_summary(frozen.table.iloc[test_indices].groupby("protein_sequence_group_id").size()),
        }
        for model, frame in predictions.items():
            aligned = frame.sort_values("sample_index")
            diag = attach_prediction_diagnostics(frozen.table, aligned.sample_index.to_numpy(), aligned.y_pred.to_numpy(), train_indices)
            diag["split"] = split
            diag["model"] = model
            diagnostic_frames.append(diag)

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(OUT / "ensemble_and_baseline_metrics.csv", index=False)
    write_json(OUT / "bootstrap_intervals.json", bootstrap_output)
    write_json(OUT / "paired_deepdta_minus_ridge.json", paired_output)
    write_json(OUT / "test_composition.json", composition)

    diagnostics = pd.concat(diagnostic_frames, ignore_index=True)
    extreme_records = []
    for (split, model), frame in diagnostics.groupby(["split", "model"]):
        ordered = frame.squared_error.sort_values(ascending=False)
        total = float(ordered.sum())
        one_percent_count = max(1, int(np.ceil(len(ordered) * 0.01)))
        extreme_records.append({"split": split, "model": model, "sample_count": len(frame),
                                "absolute_error_over_2_count": int((frame.absolute_error > 2).sum()),
                                "maximum_absolute_error": float(frame.absolute_error.max()),
                                "top_1_percent_squared_error_share": float(ordered.iloc[:one_percent_count].sum() / total),
                                "top_5_percent_squared_error_share": float(ordered.iloc[:max(1, int(np.ceil(len(ordered) * 0.05)))].sum() / total)})
    pd.DataFrame(extreme_records).to_csv(OUT / "extreme_error_summary.csv", index=False)
    top = diagnostics.sort_values("absolute_error", ascending=False).groupby(["split", "model"], group_keys=False).head(20)
    top[["split", "model", "sample_id", "drug_id", "protein_id", "pkd", "prediction", "residual", "absolute_error",
         "smiles_length", "protein_length", "protein_truncated", "train_drug_frequency", "train_protein_group_frequency"]].to_csv(OUT / "largest_residuals.csv", index=False)
    group_rows = []
    for (split, model), frame in diagnostics.groupby(["split", "model"]):
        for column in ("pkd_quantile_bin", "protein_truncated", "train_drug_frequency", "train_protein_group_frequency", "drug_id", "protein_sequence_group_id"):
            summary = grouped_error_summary(frame, column)
            summary.insert(0, "factor", column)
            summary.insert(0, "model", model)
            summary.insert(0, "split", split)
            group_rows.append(summary)
    grouped = pd.concat(group_rows, ignore_index=True)
    grouped.to_csv(OUT / "stratified_errors.csv", index=False)

    # Cold-drug validation-only affine calibration of the three-seed ensemble.
    deep_name = selected["cold_drug"]
    validation = ensemble("cold_drug", deep_name, partition="validation")
    test = ensemble("cold_drug", deep_name)
    cold_frozen = load_frozen_split(ROOT, "cold_drug")
    validation["y_true"] = cold_frozen.table.iloc[validation.sample_index.to_numpy(dtype=np.int64)].pkd.to_numpy(dtype=np.float64)
    test["y_true"] = cold_frozen.table.iloc[test.sample_index.to_numpy(dtype=np.int64)].pkd.to_numpy(dtype=np.float64)
    calibrator = fit_linear_calibrator(validation.y_true, validation.y_pred)
    calibrated = calibrator.predict(test.y_pred)
    calibration = {
        "fit_partition": "validation", "test_used_for_fit": False, "slope": calibrator.slope,
        "intercept": calibrator.intercept, "validation_samples": calibrator.fitted_sample_count,
        "prediction_mean": float(test.y_pred.mean()), "truth_mean": float(test.y_true.mean()),
        "prediction_std": float(test.y_pred.std(ddof=0)), "truth_std": float(test.y_true.std(ddof=0)),
        "before": regression_metrics(test.y_true, test.y_pred), "after": regression_metrics(test.y_true, calibrated),
    }
    write_json(OUT / "cold_drug_calibration.json", calibration)
    calibrated_frame = test.copy()
    calibrated_frame["y_pred_calibrated"] = calibrated
    calibrated_frame.to_csv(OUT / "cold_drug_calibrated_predictions.csv", index=False)

    # Figures use Matplotlib defaults intentionally.
    seed_frame.boxplot(column="rmse", by="split", figsize=(8, 5))
    plt.suptitle("")
    plt.title("DeepDTA RMSE across preregistered seeds")
    plt.ylabel("RMSE")
    plt.tight_layout(); plt.savefig(OUT / "seed_rmse_distribution.png"); plt.close()

    plot_rows = []
    for split, models in bootstrap_output.items():
        for model, intervals in models.items():
            for metric in ("rmse", "mae"):
                item = intervals[metric]
                plot_rows.append({"label": f"{split}\n{model}", "metric": metric, **item})
    plot = pd.DataFrame(plot_rows)
    for metric in ("rmse", "mae"):
        part = plot[plot.metric == metric].reset_index(drop=True)
        yerr = np.vstack([part.estimate - part.lower, part.upper - part.estimate])
        plt.figure(figsize=(12, 6)); plt.errorbar(np.arange(len(part)), part.estimate, yerr=yerr, fmt="o", capsize=3)
        plt.xticks(np.arange(len(part)), part.label, rotation=55, ha="right"); plt.ylabel(metric.upper()); plt.tight_layout()
        plt.savefig(OUT / f"{metric}_confidence_intervals.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(test.y_true, test.y_pred, s=8); axes[0].set_title("Before calibration")
    axes[1].scatter(test.y_true, calibrated, s=8); axes[1].set_title("Validation-only calibration")
    for axis in axes: axis.set_xlabel("True pKd"); axis.set_ylabel("Predicted pKd")
    fig.tight_layout(); fig.savefig(OUT / "cold_drug_calibration_scatter.png"); plt.close(fig)

    pkd_plot = grouped[(grouped.factor == "pkd_quantile_bin") & grouped.model.str.startswith("DeepDTA")]
    for split, frame in pkd_plot.groupby("split"):
        plt.plot(frame.pkd_quantile_bin.astype(str), frame.rmse, marker="o", label=split)
    plt.xlabel("Test-set pKd quartile"); plt.ylabel("RMSE"); plt.legend(); plt.tight_layout(); plt.savefig(OUT / "pkd_bin_errors.png"); plt.close()

    trunc = grouped[(grouped.factor == "protein_truncated") & grouped.model.str.startswith("DeepDTA")]
    labels = [f"{r.split}\n{'truncated' if bool(r.protein_truncated) else 'not truncated'}\nn={int(r.sample_count)}" for r in trunc.itertuples()]
    plt.figure(figsize=(10, 5)); plt.bar(np.arange(len(trunc)), trunc.rmse); plt.xticks(np.arange(len(trunc)), labels, rotation=45, ha="right")
    plt.ylabel("RMSE"); plt.tight_layout(); plt.savefig(OUT / "protein_truncation_errors.png"); plt.close()

    for split in ("random", "cold_drug", "cold_protein"):
        frozen = load_frozen_split(ROOT, split)
        plt.hist(frozen.table.iloc[frozen.partitions["test"]].pkd, bins=30, alpha=0.5, label=split)
    plt.xlabel("Test pKd"); plt.ylabel("Count"); plt.legend(); plt.tight_layout(); plt.savefig(OUT / "test_pkd_distributions.png"); plt.close()
    print(f"Stage-5 analysis written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
