"""Prediction persistence, metric evaluation, and simple diagnostic plots."""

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
from numpy.typing import ArrayLike

from deepdta_repro.metrics import regression_metrics


def save_evaluation(
    output_directory: Path,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_indices: ArrayLike,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=np.float64)
    predictions = np.asarray(y_pred, dtype=np.float64)
    indices = np.asarray(sample_indices, dtype=np.int64)
    if truth.shape != predictions.shape or truth.shape != indices.shape:
        raise ValueError("Truth, predictions, and sample indices must have equal shapes")
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics = regression_metrics(truth, predictions)
    frame = pd.DataFrame(
        {
            "sample_index": indices,
            "y_true_pkd": truth,
            "y_pred_pkd": predictions,
            "residual": truth - predictions,
        }
    ).sort_values("sample_index", kind="stable")
    with (output_directory / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        frame.to_csv(handle, index=False, lineterminator="\n", float_format="%.12g")
    result = {"metrics": metrics, "metadata": metadata, "sample_count": len(frame)}
    (output_directory / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(truth, predictions, s=8, alpha=0.5)
    axes[0].set(xlabel="True pKd", ylabel="Predicted pKd", title="Prediction scatter")
    axes[1].hist(truth - predictions, bins="auto")
    axes[1].set(xlabel="Residual (true - predicted)", ylabel="Count", title="Residuals")
    figure.tight_layout()
    figure.savefig(output_directory / "prediction_diagnostics.png", dpi=150)
    plt.close(figure)
    return result


def save_loss_curve(history: list[dict[str, float | int]], path: Path) -> None:
    epochs = [int(item["epoch"]) for item in history]
    train = [float(item["train_loss"]) for item in history]
    validation = [float(item["validation_loss"]) for item in history]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train, label="train")
    plt.plot(epochs, validation, label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training history")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
