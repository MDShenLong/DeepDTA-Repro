"""Train compact DeepDTA on one verified frozen split/fold, then evaluate test."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deepdta_repro.dataset import (
    FrozenSplit,
    create_partition_loaders,
    load_encoders,
    load_frozen_split,
)
from deepdta_repro.evaluation import save_evaluation, save_loss_curve
from deepdta_repro.models import DeepDTA, load_model_config
from deepdta_repro.training import (
    load_training_config,
    predict_model,
    set_global_seed,
    train_model,
)


def _git_head(root: Path) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def run_experiment(
    root: Path, split_name: str, *, fold: int = 0, smoke: bool = False
) -> dict[str, object]:
    frozen = load_frozen_split(root, split_name, fold=fold)
    smiles_encoder, protein_encoder = load_encoders(root)
    model_config = load_model_config(
        root / "configs" / "models" / "deepdta.yaml",
        smiles_vocab_size=smiles_encoder.vocabulary_size,
        protein_vocab_size=protein_encoder.vocabulary_size,
    )
    training_config = load_training_config(
        root / "configs" / "experiments" / "base.yaml"
    )
    if smoke:
        training_config = replace(
            training_config,
            batch_size=16,
            max_epochs=2,
            early_stopping_patience=2,
        )
        frozen = FrozenSplit(
            frozen.name,
            frozen.fold,
            frozen.table,
            {
                "train": frozen.partitions["train"][:64],
                "validation": frozen.partitions["validation"][:32],
                "test": frozen.partitions["test"][:32],
            },
            frozen.sample_sha256,
            frozen.metadata,
        )
    set_global_seed(training_config.seed)
    model = DeepDTA(model_config)
    loaders = create_partition_loaders(
        frozen,
        smiles_encoder,
        protein_encoder,
        batch_size=training_config.batch_size,
        seed=training_config.seed,
        num_workers=training_config.num_workers,
    )
    fold_label = f"fold_{fold}" if split_name == "official_setting1" else "single"
    mode = "smoke" if smoke else "formal"
    output = root / "outputs" / "experiments" / split_name / "deepdta" / mode / fold_label
    device = torch.device("cpu")
    training = train_model(
        model,
        loaders["train"],
        loaders["validation"],
        training_config,
        output,
        device=device,
    )
    # Test is accessed only after validation-selected training has finished.
    truth, predictions, sample_indices = predict_model(
        model, loaders["test"], device=device
    )
    metadata = {
        "split": split_name,
        "fold": fold if split_name == "official_setting1" else None,
        "mode": mode,
        "source_sample_sha256": frozen.sample_sha256,
        "git_commit": _git_head(root),
        "device": str(device),
        "parameter_count": model.parameter_count,
        "training_elapsed_seconds": training["elapsed_seconds"],
        "best_epoch": training["best_epoch"],
        "test_used_for_tuning": False,
        "test_sample_count": len(truth),
    }
    evaluation = save_evaluation(
        output, truth, predictions, sample_indices, metadata
    )
    save_loss_curve(training["history"], output / "loss_curve.png")
    combined = {"training": training, "evaluation": evaluation}
    (output / "run_summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(evaluation, indent=2, ensure_ascii=False))
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["official_setting1", "random", "cold_drug", "cold_protein"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    run_experiment(args.project_root, args.split, fold=args.fold, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
