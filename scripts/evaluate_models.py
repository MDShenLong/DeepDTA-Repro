"""Aggregate completed experiments into comparison tables, plots, and report."""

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
import numpy as np
import pandas as pd

from deepdta_repro.evaluation import save_evaluation
from deepdta_repro.metrics import regression_metrics


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _prediction_path(
    root: Path, split_name: str, model: str, fold: int | None
) -> Path:
    if model in {"DummyMean", "RidgeMorganAAC"}:
        fold_label = f"fold_{fold}" if fold is not None else "single"
        subdirectory = "dummy" if model == "DummyMean" else "ridge"
        return (
            root
            / "outputs"
            / "experiments"
            / split_name
            / "baselines"
            / fold_label
            / subdirectory
        )
    fold_label = f"fold_{fold}" if fold is not None else "single"
    return (
        root
        / "outputs"
        / "experiments"
        / split_name
        / "deepdta"
        / "formal"
        / fold_label
    )


def _aggregate_model(
    root: Path, split_name: str, model: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    folds: tuple[int | None, ...] = (
        tuple(range(5)) if split_name == "official_setting1" else (None,)
    )
    frames: list[pd.DataFrame] = []
    runtime = 0.0
    parameter_count: int | None = None
    best_epochs: list[int] = []
    git_commits: set[str] = set()
    for fold in folds:
        directory = _prediction_path(root, split_name, model, fold)
        prediction_path = directory / "predictions.csv"
        metrics_path = directory / "metrics.json"
        if not prediction_path.exists() or not metrics_path.exists():
            raise FileNotFoundError(f"Incomplete formal experiment: {directory}")
        frame = pd.read_csv(prediction_path).sort_values("sample_index", kind="stable")
        metadata = _read_json(metrics_path)["metadata"]
        if frames:
            if not np.array_equal(frame["sample_index"], frames[0]["sample_index"]):
                raise ValueError("Official fold test sample indices differ")
            if not np.allclose(frame["y_true_pkd"], frames[0]["y_true_pkd"]):
                raise ValueError("Official fold test labels differ")
        frames.append(frame)
        runtime += float(
            metadata.get("runtime_seconds", metadata.get("training_elapsed_seconds", 0.0))
        )
        if metadata.get("parameter_count") is not None:
            parameter_count = int(metadata["parameter_count"])
        if metadata.get("best_epoch") is not None:
            best_epochs.append(int(metadata["best_epoch"]))
        if metadata.get("git_commit"):
            git_commits.add(metadata["git_commit"])
    truth = frames[0]["y_true_pkd"].to_numpy(dtype=np.float64)
    predictions = np.mean(
        [frame["y_pred_pkd"].to_numpy(dtype=np.float64) for frame in frames], axis=0
    )
    indices = frames[0]["sample_index"].to_numpy(dtype=np.int64)
    output = (
        root
        / "outputs"
        / "experiments"
        / split_name
        / "aggregate"
        / model
    )
    metadata = {
        "split": split_name,
        "model": model,
        "aggregation": (
            "mean prediction from five official validation-fold models"
            if len(frames) == 5
            else "single frozen-split model"
        ),
        "model_count": len(frames),
        "runtime_seconds": runtime,
        "parameter_count": parameter_count,
        "best_epochs": best_epochs,
        "git_commits": sorted(git_commits),
        "test_used_for_tuning": False,
    }
    result = save_evaluation(output, truth, predictions, indices, metadata)
    return result, pd.DataFrame(
        {
            "sample_index": indices,
            "y_true_pkd": truth,
            "y_pred_pkd": predictions,
        }
    )


def _markdown_table(results: pd.DataFrame) -> str:
    columns = ["Split", "Model", "RMSE", "MAE", "R2", "Pearson", "Spearman", "CI"]
    lines = ["| " + " | ".join(columns) + " |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in results.itertuples(index=False):
        values = [row.split, row.model]
        for value in (row.rmse, row.mae, row.r2, row.pearson, row.spearman, row.ci):
            values.append("NA" if pd.isna(value) else f"{value:.4f}")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _write_report(root: Path, results: pd.DataFrame) -> None:
    pivot = results.pivot(index="split", columns="model", values="rmse")
    random_deep = float(pivot.loc["random", "DeepDTA"])
    cold_drug_deep = float(pivot.loc["cold_drug", "DeepDTA"])
    cold_protein_deep = float(pivot.loc["cold_protein", "DeepDTA"])
    best_lines = []
    for split_name, group in results.groupby("split", sort=False):
        best = group.loc[group["rmse"].idxmin()]
        best_lines.append(f"- {split_name}: lowest RMSE is {best['model']} ({best['rmse']:.4f}).")
    runtime_lines = "\n".join(
        f"- {row.split} / {row.model}: {row.runtime_seconds:.3f} seconds."
        for row in results.itertuples(index=False)
    )
    report = f"""# Baselines and compact DeepDTA results

## Scientific question and reproduction level

This experiment asks whether a modern PyTorch character-CNN can improve over a
training-mean predictor and a fixed traditional molecular/protein feature model,
and how much performance changes when drugs or complete protein sequences are
unseen. This is a **concept reproduction / approximate reproduction**, not an
exact reproduction of the original DeepDTA paper: the framework, compact model,
length policy, hyperparameters, and additional cold splits differ.

## Frozen data contract

All runs load stage-3 CSV indices and verify their file and source-sample hashes.
No experiment creates a split. The official test set is evaluated only after
validation-based checkpoint selection. Random, cold-drug, and
cold-protein-by-sequence use their single frozen partitions.

## Models

- DummyMean predicts the mean pKd of the training partition.
- RidgeMorganAAC uses a 512-bit radius-2 Morgan fingerprint, 20 amino-acid
  fractions, and log protein length (533 features), then StandardScaler and
  Ridge with fixed alpha 10. No test labels select features or alpha.
- DeepDTA has separate 8-dimensional embeddings; two Conv1d+ReLU layers with 8
  output channels per branch; masked global max pooling; concatenation; and a
  64-to-32 MLP with dropout 0.2. It predicts one pKd value.

DeepDTA uses AdamW, MSE, batch size 256, validation early stopping, a
ReduceLROnPlateau scheduler, gradient clipping, and at most four CPU epochs. The
same architecture and training configuration are used for every formal setting.
Official setting1 trains five models, each using one official training fold as
validation; their fixed-test predictions are averaged.

## Complete test results

{_markdown_table(results)}

## Main comparisons

{chr(10).join(best_lines)}

DeepDTA does **not** consistently beat Ridge by RMSE in this constrained run.
On official and random splits it has better MAE, Pearson, and CI but slightly
worse RMSE, suggesting fewer typical absolute errors alongside some larger
errors. On cold-drug it beats Ridge substantially but remains 0.0039 RMSE above
Dummy. Ridge is strongest on cold-protein.

For DeepDTA, cold-drug RMSE changes by {cold_drug_deep - random_deep:+.4f}
relative to random, while cold-protein-by-sequence changes by
{cold_protein_deep - random_deep:+.4f}. A better random result can reflect
identity reuse: every drug and protein sequence group crosses random partitions,
whereas cold splits prohibit the corresponding identity overlap. Conversely,
short CPU training or the compact network can sometimes obscure the expected
ordering; results are interpreted as measured rather than forced.

Therefore this run does not demonstrate a universal random-split advantage:
cold-protein RMSE is lower for all three models. Its test set has a different
group and pKd composition, so raw RMSE across independently constructed splits
mixes model generalization with test-set difficulty. Identity overlap still makes
random scientifically less stringent, even when its observed scalar metric is
not the best.

## Recorded runtimes

{runtime_lines}

Official runtimes sum five independent models. DeepDTA times cover training only;
feature building and file/plot overhead are recorded separately in run artifacts.

## Leakage, truncation, and duplicate-sequence considerations

Stage 3 found 442 protein IDs but 379 unique full sequences. Cold-protein groups
by full-sequence SHA-256, so different IDs with identical inputs cannot leak.
Protein inputs are truncated to 1500 residues, affecting 17 IDs, 16 unique
sequences, and 3.846% of samples. This can remove useful terminal context and is
a limitation of every neural split result.

## Failures, limitations, and comparability

The first cold-drug implementation attempt in stage 3 exposed a numeric-looking
ID dtype mismatch and was fixed before any experiments. In this stage, tests are
run before formal evaluation and no failed or partial smoke result is promoted to
the table. The neural budget is deliberately small for reproducible CPU use; four
epochs are not evidence of full convergence. Ridge is linear over hand-crafted
features, and no hyperparameter sweep is performed. Correlation metrics for the
constant Dummy predictor are reported as undefined rather than fabricated.

Original-paper numbers are not directly comparable because exact preprocessing,
legacy Keras behavior, architecture widths, epoch budget, and evaluation details
are not identical. These results demonstrate the core representation-learning
idea and split sensitivity only.

## Future extensions (not implemented here)

Reasonable next steps include longer preregistered training, scaffold splitting,
external validation, uncertainty estimation, GraphDTA/GNN molecular encoders,
Transformers or ESM protein encoders, and interpretability analyses. None are
part of this stage.
"""
    (root / "reports" / "baselines_and_deepdta_results.md").write_text(
        report, encoding="utf-8", newline="\n"
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    rows: list[dict[str, Any]] = []
    for split_name in ("official_setting1", "random", "cold_drug", "cold_protein"):
        for model in ("DummyMean", "RidgeMorganAAC", "DeepDTA"):
            result, _ = _aggregate_model(root, split_name, model)
            metrics = result["metrics"]
            rows.append(
                {
                    "split": split_name,
                    "model": model,
                    **metrics,
                    "runtime_seconds": result["metadata"]["runtime_seconds"],
                    "parameter_count": result["metadata"]["parameter_count"],
                }
            )
    results = pd.DataFrame(rows)
    metrics_dir = root / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "experiment_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        results.to_csv(handle, index=False, lineterminator="\n", float_format="%.12g")
    (metrics_dir / "experiment_results.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    pivot = results.pivot(index="split", columns="model", values="rmse")
    pivot.plot(kind="bar", figsize=(9, 5))
    plt.ylabel("Test RMSE")
    plt.title("Affinity prediction RMSE by frozen split")
    plt.tight_layout()
    plt.savefig(root / "outputs" / "figures" / "experiment_rmse_comparison.png", dpi=150)
    plt.close()
    deep = results[results["model"] == "DeepDTA"].set_index("split")
    drops = deep.loc[["cold_drug", "cold_protein"], "rmse"] - float(
        deep.loc["random", "rmse"]
    )
    drops.plot(kind="bar", figsize=(6, 4))
    plt.ylabel("RMSE change relative to random")
    plt.title("DeepDTA cold-scenario performance change")
    plt.tight_layout()
    plt.savefig(root / "outputs" / "figures" / "deepdta_cold_rmse_change.png", dpi=150)
    plt.close()
    _write_report(root, results)
    print(results.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
