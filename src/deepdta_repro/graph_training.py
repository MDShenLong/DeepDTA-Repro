"""Validation-only early-stopped training for GraphDTA."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

from deepdta_repro.graph_models import GraphDTA
from deepdta_repro.training import save_checkpoint_atomic, set_global_seed


@dataclass(frozen=True)
class GraphTrainingConfig:
    seed: int = 2025
    batch_size: int = 256
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    max_epochs: int = 15
    early_stopping_patience: int = 4
    scheduler_patience: int = 2
    scheduler_factor: float = 0.5
    gradient_clip_norm: float = 5.0
    num_workers: int = 0

    def validate(self) -> None:
        if self.seed < 0 or self.batch_size <= 0 or self.learning_rate <= 0 or self.max_epochs <= 0:
            raise ValueError("Invalid GraphDTA training configuration")
        if self.weight_decay < 0 or self.early_stopping_patience < 1 or self.scheduler_patience < 0:
            raise ValueError("Invalid regularization/patience")


def load_graph_training_config(path: Path) -> GraphTrainingConfig:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = set(GraphTrainingConfig.__dataclass_fields__)
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Invalid graph training config fields in {path}")
    config = GraphTrainingConfig(**value); config.validate(); return config


def _forward(model: GraphDTA, batch: dict[str, object], device: torch.device) -> torch.Tensor:
    return model(batch["graph"].to(device), batch["protein_ids"].to(device), batch["protein_mask"].to(device))


def _loss(model: GraphDTA, loader, device: torch.device) -> float:
    model.eval(); total = 0.0; count = 0
    with torch.no_grad():
        for batch in loader:
            loss = nn.functional.mse_loss(_forward(model, batch, device), batch["label"].to(device))
            total += float(loss.detach()) * len(batch["label"]); count += len(batch["label"])
    return total / count


def load_graph_checkpoint(path: Path, model: GraphDTA, *, device: torch.device | str = "cpu") -> dict:
    value = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(value["model_state"])
    return value


def train_graph_model(model: GraphDTA, train_loader, validation_loader, config: GraphTrainingConfig,
                      output: Path, *, device: torch.device) -> dict[str, object]:
    config.validate(); set_global_seed(config.seed); model.to(device); output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=config.scheduler_factor,
                                                           patience=config.scheduler_patience)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train(); total = 0.0; count = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = _forward(model, batch, device)
            loss = nn.functional.mse_loss(prediction, batch["label"].to(device)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm); optimizer.step()
            total += float(loss.detach()) * len(batch["label"]); count += len(batch["label"])
        validation_loss = _loss(model, validation_loader, device); scheduler.step(validation_loss)
        history.append({"epoch": epoch, "train_loss": total / count, "validation_loss": validation_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        improved = validation_loss < best - 1e-12
        if improved: best, best_epoch, stale = validation_loss, epoch, 0
        else: stale += 1
        state = {"epoch": epoch, "best_epoch": best_epoch, "best_validation_loss": best,
                 "model_state": model.state_dict(), "model_config": model.configuration(),
                 "training_config": asdict(config), "history": history}
        save_checkpoint_atomic(output / "latest_checkpoint.pt", state)
        if improved: save_checkpoint_atomic(output / "best_checkpoint.pt", state)
        if stale >= config.early_stopping_patience: break
    elapsed = time.perf_counter() - started
    load_graph_checkpoint(output / "best_checkpoint.pt", model, device=device)
    result = {"history": history, "best_epoch": best_epoch, "best_validation_loss": best,
              "elapsed_seconds": elapsed, "parameter_count": model.parameter_count, "device": str(device),
              "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
              "model_config": model.configuration(), "training_config": asdict(config)}
    (output / "training_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def predict_graph_model(model: GraphDTA, loader, *, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.to(device); model.eval(); truth, predictions, indices = [], [], []
    with torch.no_grad():
        for batch in loader:
            predictions.append(_forward(model, batch, device).cpu().numpy())
            truth.append(batch["label"].numpy()); indices.append(batch["sample_index"].numpy())
    return np.concatenate(truth), np.concatenate(predictions), np.concatenate(indices)
