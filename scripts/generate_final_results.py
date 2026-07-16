"""Generate final authoritative tables and presentation-ready figures."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deepdta_repro.dataset import load_frozen_split
from deepdta_repro.finalization import write_final_results


def _ensemble(paths: list[Path], truth: np.ndarray) -> np.ndarray:
    frames = [pd.read_csv(path).sort_values("sample_index") for path in paths]
    return np.mean([frame.y_pred.to_numpy() for frame in frames], axis=0)


def main() -> int:
    csv_path, json_path = write_final_results(ROOT)
    table = pd.read_csv(csv_path); primary = table[table.is_primary_display]
    figures = ROOT / "outputs/final/figures"; figures.mkdir(parents=True, exist_ok=True)
    split_order = ["official_setting1", "random", "cold_drug", "cold_protein", "scaffold"]

    pivot = primary.pivot(index="split", columns="model", values="rmse").reindex(split_order)
    pivot.plot(kind="bar", figsize=(11, 5)); plt.ylabel("RMSE (lower is better)"); plt.title("Primary model comparison")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(figures / "01_primary_rmse_by_split.png", dpi=160); plt.close()

    improvement = pivot.apply(lambda column: pivot["Dummy"] - column)
    improvement.drop(columns="Dummy").plot(kind="bar", figsize=(11, 5)); plt.axhline(0)
    plt.ylabel("RMSE improvement versus Dummy"); plt.title("Improvement over training-mean baseline")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(figures / "02_rmse_improvement_vs_dummy.png", dpi=160); plt.close()

    difference = pivot["GraphDTA"] - pivot["DeepDTA-tuned"]
    difference.plot(kind="bar", figsize=(8, 4)); plt.axhline(0); plt.ylabel("GraphDTA RMSE - DeepDTA RMSE")
    plt.title("Molecular graph benefit is split-dependent"); plt.xticks(rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(figures / "03_graphdta_minus_deepdta.png", dpi=160); plt.close()

    frozen = load_frozen_split(ROOT, "cold_drug"); test = np.sort(frozen.partitions["test"])
    truth = frozen.table.iloc[test].pkd.to_numpy(dtype=float)
    selected_deep = json.loads((ROOT / "outputs/stage5/selection/selected_models.json").read_text(encoding="utf-8"))["cold_drug"]["model"]
    deep = _ensemble([ROOT / "outputs/stage5/formal/cold_drug" / selected_deep / f"seed_{seed}/test_predictions.csv"
                      for seed in (2025, 3407, 7919)], truth)
    graph = _ensemble([ROOT / f"outputs/stage6/formal/cold_drug/GraphDTA/seed_{seed}/test_predictions.csv"
                       for seed in (2025, 3407, 7919)], truth)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    axes[0].scatter(truth, deep, s=8); axes[0].set_title("DeepDTA ensemble")
    axes[1].scatter(truth, graph, s=8); axes[1].set_title("GraphDTA ensemble")
    for axis in axes: axis.set_xlabel("True pKd"); axis.set_ylabel("Predicted pKd")
    fig.suptitle("Cold-drug predictions: both models compress the range"); fig.tight_layout()
    fig.savefig(figures / "04_cold_drug_true_vs_predicted.png", dpi=160); plt.close(fig)

    bins = pd.qcut(pd.Series(truth), q=4, duplicates="drop")
    rows = []
    for name, prediction in (("DeepDTA-tuned", deep), ("GraphDTA", graph)):
        frame = pd.DataFrame({"truth": truth, "prediction": prediction, "bin": bins})
        for interval, group in frame.groupby("bin", observed=True):
            rows.append({"model": name, "pKd interval": str(interval),
                         "rmse": float(np.sqrt(np.mean((group.truth - group.prediction) ** 2)))})
    pd.DataFrame(rows).pivot(index="pKd interval", columns="model", values="rmse").plot(kind="bar", figsize=(8, 4))
    plt.ylabel("RMSE"); plt.title("Cold-drug error by observed-pKd interval"); plt.xticks(rotation=15, ha="right")
    plt.tight_layout(); plt.savefig(figures / "05_cold_drug_pkd_interval_error.png", dpi=160); plt.close()

    extreme = pd.read_csv(ROOT / "outputs/stage6/analysis/extreme_error_summary.csv")
    extreme = extreme[(extreme.split == "cold_drug") & extreme.model.isin(["DeepDTA", "GraphDTA", "HistGradientBoosting"])]
    extreme.set_index("model").top_5_percent_squared_error_share.mul(100).plot(kind="bar", figsize=(7, 4))
    plt.ylabel("Share of total squared error (%)"); plt.title("Cold-drug error concentration in worst 5% of samples")
    plt.xticks(rotation=15, ha="right"); plt.tight_layout(); plt.savefig(figures / "06_cold_drug_top5_error_share.png", dpi=160); plt.close()

    cost = primary[(primary.model.isin(["Ridge", "HistGradientBoosting", "DeepDTA-tuned", "GraphDTA"])) &
                   primary.training_seconds.notna() & (primary.training_seconds > 0)].copy()
    markers = {name: marker for name, marker in zip(cost.model.unique(), ["o", "s", "^", "D"], strict=False)}
    for name, group in cost.groupby("model"):
        plt.scatter(group.training_seconds, group.rmse, s=np.sqrt(group.parameter_count.fillna(1) + 1) * 3,
                    marker=markers[name], label=name)
    plt.xscale("log"); plt.xlabel("Recorded training time (seconds, log scale)"); plt.ylabel("RMSE")
    plt.title("Cost-performance trade-off (marker size reflects parameter count)"); plt.legend(); plt.tight_layout()
    plt.savefig(figures / "07_cost_performance.png", dpi=160); plt.close()

    fig, axis = plt.subplots(figsize=(12, 3)); axis.axis("off")
    labels = ["Official data audit", "Stable sample table", "Frozen splits", "Strong baselines",
              "DeepDTA", "Multi-seed robustness", "GraphDTA", "Evidence-based conclusion"]
    xs = np.linspace(0.06, 0.94, len(labels))
    for index, (x, label) in enumerate(zip(xs, labels, strict=True)):
        axis.text(x, 0.5, label, ha="center", va="center", wrap=True,
                  bbox={"boxstyle": "round", "facecolor": "none"})
        if index < len(labels) - 1: axis.annotate("", xy=(xs[index + 1] - .045, .5), xytext=(x + .045, .5), arrowprops={"arrowstyle": "->"})
    axis.set_title("DeepDTA-Repro workflow"); fig.tight_layout(); fig.savefig(figures / "08_project_workflow.png", dpi=160); plt.close(fig)
    print(f"Final table: {csv_path}\nFinal JSON: {json_path}\nFigures: {figures}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
