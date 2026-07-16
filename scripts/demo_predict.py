"""Load a trained DeepDTA checkpoint and predict one existing Davis pair.

This is a reproducibility demonstration, not a clinical or experimental tool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from deepdta_repro.data import read_sample_table
from deepdta_repro.dataset import load_encoders
from deepdta_repro.models import DeepDTA, DeepDTAConfig
from deepdta_repro.training import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    ROOT / "outputs" / "experiments" / "random" / "deepdta" / "formal"
    / "single" / "best_checkpoint.pt"
)


def predict_existing_pair(
    root: Path,
    checkpoint_path: Path,
    sample_index: int,
    *,
    device_name: str = "cpu",
) -> dict[str, object]:
    """Predict one existing Davis row without fitting or modifying any model."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run the Stage-4 random "
            "DeepDTA experiment first; checkpoints are intentionally not committed."
        )
    table_path = root / "data" / "processed" / "davis_samples.csv"
    if not table_path.exists():
        raise FileNotFoundError(
            "Prepared Davis table is absent. Run scripts\\prepare_data.py first."
        )
    table = read_sample_table(table_path)
    if sample_index < 0 or sample_index >= len(table):
        raise IndexError(f"sample_index must be between 0 and {len(table) - 1}")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this environment")
    device = torch.device(device_name)

    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config_values = dict(raw_checkpoint["model_config"])
    for field in ("smiles_kernel_sizes", "protein_kernel_sizes", "hidden_dims"):
        config_values[field] = tuple(config_values[field])
    model = DeepDTA(DeepDTAConfig(**config_values))
    load_checkpoint(checkpoint_path, model, device=device)
    model.to(device).eval()

    smiles_encoder, protein_encoder = load_encoders(root)
    row = table.iloc[sample_index]
    smiles_ids, smiles_mask = smiles_encoder.encode(str(row["canonical_smiles"]))
    protein_ids, protein_mask = protein_encoder.encode(str(row["protein_sequence"]))
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(smiles_ids).unsqueeze(0).to(device),
            torch.from_numpy(smiles_mask).unsqueeze(0).to(device),
            torch.from_numpy(protein_ids).unsqueeze(0).to(device),
            torch.from_numpy(protein_mask).unsqueeze(0).to(device),
        )
    return {
        "sample_index": sample_index,
        "sample_id": str(row["sample_id"]),
        "drug_id": str(row["drug_id"]),
        "protein_id": str(row["protein_id"]),
        "predicted_pkd": float(prediction.item()),
        "observed_pkd": float(row["pkd"]),
        "device": str(device),
        "checkpoint": checkpoint_path.relative_to(root).as_posix()
        if checkpoint_path.is_relative_to(root)
        else str(checkpoint_path),
        "disclaimer": (
            "Educational reproducibility demonstration only; not validated for "
            "clinical, safety, dosing, or experimental decision-making."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = predict_existing_pair(
        args.project_root.resolve(), args.checkpoint.resolve(), args.sample_index,
        device_name=args.device,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
