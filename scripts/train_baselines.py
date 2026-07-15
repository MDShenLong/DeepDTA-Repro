"""Train and evaluate fixed Dummy and Morgan+composition Ridge baselines."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from deepdta_repro.baselines import DummyMeanRegressor, RidgeAffinityRegressor
from deepdta_repro.dataset import load_frozen_split
from deepdta_repro.evaluation import save_evaluation
from deepdta_repro.features import FeatureConfig, build_feature_matrix


def _git_head(root: Path) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _load_config(path: Path) -> tuple[FeatureConfig, float]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict) or set(value) != {"morgan_radius", "morgan_bits", "alpha"}:
        raise ValueError("Ridge config must contain morgan_radius, morgan_bits, and alpha")
    config = FeatureConfig(value["morgan_radius"], value["morgan_bits"])
    if config.morgan_radius < 0 or config.morgan_bits <= 0 or value["alpha"] <= 0:
        raise ValueError("Invalid Ridge feature/model parameters")
    return config, float(value["alpha"])


def _run_partition(
    root: Path,
    split_name: str,
    fold: int,
    features: np.ndarray,
    feature_config: FeatureConfig,
    alpha: float,
) -> dict[str, Any]:
    frozen = load_frozen_split(root, split_name, fold=fold)
    train_indices = frozen.partitions["train"]
    test_indices = frozen.partitions["test"]
    train_labels = frozen.table.iloc[train_indices]["pkd"].to_numpy(dtype=np.float64)
    test_labels = frozen.table.iloc[test_indices]["pkd"].to_numpy(dtype=np.float64)
    fold_label = f"fold_{fold}" if split_name == "official_setting1" else "single"
    base = root / "outputs" / "experiments" / split_name / "baselines" / fold_label
    common = {
        "split": split_name,
        "fold": fold if split_name == "official_setting1" else None,
        "source_sample_sha256": frozen.sample_sha256,
        "git_commit": _git_head(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "test_used_for_tuning": False,
    }
    outputs: dict[str, Any] = {}
    started = time.perf_counter()
    dummy = DummyMeanRegressor().fit(train_labels)
    dummy_predictions = dummy.predict(len(test_indices))
    dummy_seconds = time.perf_counter() - started
    dummy_metadata = {
        **common,
        "model": "DummyMean",
        "training_mean_pkd": dummy.mean_,
        "feature_dimension": 0,
        "runtime_seconds": dummy_seconds,
    }
    outputs["DummyMean"] = save_evaluation(
        base / "dummy", test_labels, dummy_predictions, test_indices, dummy_metadata
    )

    started = time.perf_counter()
    ridge = RidgeAffinityRegressor(alpha=alpha).fit(
        features[train_indices], train_labels
    )
    ridge_predictions = ridge.predict(features[test_indices])
    ridge_seconds = time.perf_counter() - started
    ridge_metadata = {
        **common,
        "model": "RidgeMorganAAC",
        "features": {
            "morgan_radius": feature_config.morgan_radius,
            "morgan_bits": feature_config.morgan_bits,
            "protein_features": "20 amino-acid fractions + log1p sequence length",
            "feature_dimension": feature_config.feature_dimension,
        },
        "parameters": ridge.parameters(),
        "runtime_seconds": ridge_seconds,
    }
    outputs["RidgeMorganAAC"] = save_evaluation(
        base / "ridge", test_labels, ridge_predictions, test_indices, ridge_metadata
    )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["official_setting1", "random", "cold_drug", "cold_protein"],
    )
    args = parser.parse_args()
    root = args.project_root
    reference = load_frozen_split(root, "random")
    feature_config, alpha = _load_config(root / "configs" / "models" / "ridge.yaml")
    started = time.perf_counter()
    features = build_feature_matrix(reference.table, feature_config)
    feature_seconds = time.perf_counter() - started
    results: dict[str, Any] = {
        "feature_build_seconds": feature_seconds,
        "feature_dimension": feature_config.feature_dimension,
        "splits": {},
    }
    for split_name in args.splits:
        folds = range(5) if split_name == "official_setting1" else (0,)
        results["splits"][split_name] = {
            str(fold): _run_partition(
                root, split_name, fold, features, feature_config, alpha
            )
            for fold in folds
        }
    path = root / "outputs" / "experiments" / "baseline_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Baseline results written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
