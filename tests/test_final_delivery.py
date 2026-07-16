from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from deepdta_repro.data_download import sha256_file
from deepdta_repro.dataset import load_encoders
from deepdta_repro.finalization import build_final_records
from deepdta_repro.models import DeepDTA, load_model_config
from deepdta_repro.training import save_checkpoint_atomic


ROOT = Path(__file__).resolve().parents[1]


def test_final_records_separate_seed_mean_and_ensemble() -> None:
    records = build_final_records(ROOT)
    table = pd.DataFrame(records)
    assert len(table) == 75
    assert set(table[table.model == "GraphDTA"].result_variant) == {
        "single_seed", "seed_mean", "three_seed_ensemble", "validation_linear_calibrated"
    }
    calibrated = table[table.result_variant == "validation_linear_calibrated"]
    assert len(calibrated) == 6
    assert set(calibrated.calibration_fit_partition) == {"validation"}
    assert not calibrated.test_used_for_calibration.any()
    primary = table[table.is_primary_display]
    assert len(primary) == 25
    assert set(primary.result_variant) == {"deterministic", "three_seed_ensemble"}


def test_final_csv_json_are_consistent(tmp_path: Path) -> None:
    # Use the real immutable inputs but write to a temporary project facade.
    # The production writer is already exercised by the checked-in artifacts.
    csv = pd.read_csv(ROOT / "outputs/final/final_model_comparison.csv")
    payload = json.loads((ROOT / "outputs/final/final_model_comparison.json").read_text(encoding="utf-8"))
    assert len(csv) == payload["record_count"] == len(payload["records"])
    assert not any(np.isinf(csv[metric].dropna()).any() for metric in ["rmse", "mae", "r2", "ci"])
    assert payload["records"][0]["pearson"] is None
    del tmp_path


def test_final_report_key_metrics_match_authoritative_table() -> None:
    table = pd.read_csv(ROOT / "outputs/final/final_model_comparison.csv")
    report = (ROOT / "reports/final_research_report.md").read_text(encoding="utf-8")
    pairs = [
        ("cold_drug", "GraphDTA"),
        ("cold_drug", "DeepDTA-tuned"),
        ("official_setting1", "HistGradientBoosting"),
        ("scaffold", "DeepDTA-tuned"),
    ]
    for split, model in pairs:
        row = table[(table.split == split) & (table.model == model) & table.is_primary_display].iloc[0]
        assert f"{row.rmse:.3f}" in report


def test_readme_commands_reference_existing_scripts() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required = (
        "scripts\\download_data.py", "scripts\\prepare_data.py",
        "scripts\\train_deepdta.py", "scripts\\stage5_experiments.py",
        "scripts\\stage6_experiments.py", "scripts\\generate_final_results.py",
        "scripts\\demo_predict.py", "scripts\\verify_project.py",
    )
    assert all(command in readme for command in required)
    for command in required:
        assert (ROOT / command.replace("\\", "/")).exists()


def test_demo_loads_checkpoint_and_runs_on_cpu(tmp_path: Path) -> None:
    from scripts.demo_predict import predict_existing_pair

    smiles, protein = load_encoders(ROOT)
    config = load_model_config(
        ROOT / "configs/models/deepdta.yaml",
        smiles_vocab_size=smiles.vocabulary_size,
        protein_vocab_size=protein.vocabulary_size,
    )
    model = DeepDTA(config)
    checkpoint = tmp_path / "demo.pt"
    save_checkpoint_atomic(checkpoint, {
        "model_state": model.state_dict(), "model_config": asdict(config), "epoch": 0
    })
    output = predict_existing_pair(ROOT, checkpoint, 0, device_name="cpu")
    assert output["device"] == "cpu"
    assert np.isfinite(output["predicted_pkd"])
    assert "not validated" in str(output["disclaimer"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA optional")
def test_demo_can_use_cuda_when_available(tmp_path: Path) -> None:
    from scripts.demo_predict import predict_existing_pair

    smiles, protein = load_encoders(ROOT)
    config = load_model_config(
        ROOT / "configs/models/deepdta.yaml",
        smiles_vocab_size=smiles.vocabulary_size,
        protein_vocab_size=protein.vocabulary_size,
    )
    model = DeepDTA(config)
    checkpoint = tmp_path / "demo_cuda.pt"
    save_checkpoint_atomic(checkpoint, {"model_state": model.state_dict(), "model_config": asdict(config)})
    assert predict_existing_pair(ROOT, checkpoint, 0, device_name="cuda")["device"] == "cuda"


def test_historical_hashes_and_frozen_metadata_unchanged() -> None:
    expected = {
        "outputs/metrics/experiment_results.json": "11386c5013fc69456981be2042f05124ed651a3d49339cba8f9ef025f35b561a",
        "outputs/stage5/analysis/ensemble_and_baseline_metrics.csv": "f82311a767ff0dc0c60bfea5581ea5e11d8ed40abb3360ea2db855ebb93a8fb7",
        "outputs/stage6/analysis/model_comparison.csv": "61583135da3885ed4c387254ed48c53f8569730f351aa7867168de20d0a8fdff",
        "data/splits/scaffold/metadata.json": "af1e16773c49b92ba9b47d02866dd5c8584a0d222b8913543940d977ad345370",
    }
    assert all(sha256_file(ROOT / path) == digest for path, digest in expected.items())


def test_configs_are_portable_and_final_outputs_are_small() -> None:
    for path in (ROOT / "configs").rglob("*"):
        if path.is_file() and path.suffix in {".yaml", ".yml", ".json"}:
            text = path.read_text(encoding="utf-8")
            assert ":\\" not in text and ":/" not in text
    files = [path for path in (ROOT / "outputs/final").rglob("*") if path.is_file()]
    assert files and max(path.stat().st_size for path in files) < 1_000_000


def test_verification_script_quick_mode() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/verify_project.py", "--skip-tests", "--allow-dirty"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Delivery status: PASS" in completed.stdout
