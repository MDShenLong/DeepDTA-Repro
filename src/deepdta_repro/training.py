"""Reproducible train/validation-only PyTorch training with safe checkpoints."""

from __future__ import annotations

import json
import os
import platform
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from deepdta_repro.models import DeepDTA


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 2025
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 5
    early_stopping_patience: int = 2
    scheduler_patience: int = 1
    scheduler_factor: float = 0.5
    gradient_clip_norm: float = 5.0
    num_workers: int = 0

    def validate(self) -> None:
        if self.seed < 0 or self.batch_size <= 0 or self.max_epochs <= 0:
            raise ValueError("seed must be non-negative and batch_size/max_epochs positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.early_stopping_patience < 1 or self.scheduler_patience < 0:
            raise ValueError("Invalid early stopping or scheduler patience")
        if not 0 < self.scheduler_factor < 1 or self.gradient_clip_norm <= 0:
            raise ValueError("Invalid scheduler factor or gradient clip norm")


def load_training_config(path: Path) -> TrainingConfig:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Training config must be a YAML mapping: {path}")
    expected = set(TrainingConfig.__dataclass_fields__)
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown or missing:
        raise ValueError(
            f"Invalid training config fields; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    config = TrainingConfig(**value)
    config.validate()
    return config


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch_loss(
    model: DeepDTA,
    batch: dict[str, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    predictions = model(
        batch["smiles_ids"].to(device),
        batch["smiles_mask"].to(device),
        batch["protein_ids"].to(device),
        batch["protein_mask"].to(device),
    )
    labels = batch["label"].to(device)
    if predictions.shape != labels.shape:
        raise ValueError("Prediction and label shapes differ")
    return criterion(predictions, labels)


def _validation_loss(
    model: DeepDTA,
    loader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            loss = _batch_loss(model, batch, criterion, device)
            size = len(batch["label"])
            total += float(loss.item()) * size
            count += size
    return total / count


def save_checkpoint_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(
    path: Path,
    model: DeepDTA,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def train_model(
    model: DeepDTA,
    train_loader: DataLoader[dict[str, torch.Tensor]],
    validation_loader: DataLoader[dict[str, torch.Tensor]],
    config: TrainingConfig,
    output_directory: Path,
    *,
    device: torch.device | None = None,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train using only train and validation loaders; test is absent by design."""
    config.validate()
    set_global_seed(config.seed)
    device = device or select_device()
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )
    criterion = nn.MSELoss()
    history: list[dict[str, float | int]] = []
    best_validation = float("inf")
    best_epoch = 0
    start_epoch = 1
    if resume_checkpoint is not None:
        checkpoint = load_checkpoint(
            resume_checkpoint, model, optimizer=optimizer, device=device
        )
        history = list(checkpoint.get("history", []))
        best_validation = float(checkpoint["best_validation_loss"])
        best_epoch = int(checkpoint["best_epoch"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])

    output_directory.mkdir(parents=True, exist_ok=True)
    best_path = output_directory / "best_checkpoint.pt"
    latest_path = output_directory / "latest_checkpoint.pt"
    started = time.perf_counter()
    epochs_without_improvement = 0
    for epoch in range(start_epoch, config.max_epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, batch, criterion, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            size = len(batch["label"])
            total += float(loss.item()) * size
            count += size
        train_loss = total / count
        validation_loss = _validation_loss(model, validation_loader, criterion, device)
        scheduler.step(validation_loss)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        improved = validation_loss < best_validation - 1e-12
        if improved:
            best_validation = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        state = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "model_config": model.configuration(),
            "training_config": asdict(config),
            "history": history,
        }
        save_checkpoint_atomic(latest_path, state)
        if improved:
            save_checkpoint_atomic(best_path, state)
        if epochs_without_improvement >= config.early_stopping_patience:
            break
    elapsed = time.perf_counter() - started
    load_checkpoint(best_path, model, device=device)
    result = {
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation,
        "elapsed_seconds": elapsed,
        "device": str(device),
        "parameter_count": model.parameter_count,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "model_config": model.configuration(),
        "training_config": asdict(config),
    }
    (output_directory / "training_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def predict_model(
    model: DeepDTA,
    loader: DataLoader[dict[str, torch.Tensor]],
    *,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = device or select_device()
    model.to(device)
    model.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch["smiles_ids"].to(device),
                batch["smiles_mask"].to(device),
                batch["protein_ids"].to(device),
                batch["protein_mask"].to(device),
            )
            predictions.append(output.cpu().numpy())
            labels.append(batch["label"].numpy())
            indices.append(batch["sample_index"].numpy())
    return np.concatenate(labels), np.concatenate(predictions), np.concatenate(indices)
