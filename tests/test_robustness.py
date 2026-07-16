from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from deepdta_repro.data_download import sha256_file
from deepdta_repro.robustness import (
    bootstrap_metrics,
    fit_linear_calibrator,
    paired_bootstrap_difference,
)


ROOT = Path(__file__).resolve().parents[1]


def test_stage5_seed_protocol_is_preregistered() -> None:
    protocol = yaml.safe_load((ROOT / "configs/stage5/protocol.yaml").read_text(encoding="utf-8"))
    assert protocol["seeds"] == [2025, 3407, 7919]
    assert len(set(protocol["seeds"])) == 3
    assert protocol["test_policy"] == "evaluate_only_after_validation_selection"


def test_bootstrap_is_deterministic() -> None:
    truth = np.linspace(5.0, 9.0, 20)
    prediction = truth + np.sin(truth) * 0.2
    first = bootstrap_metrics(truth, prediction, seed=17, resamples=30)
    second = bootstrap_metrics(truth, prediction, seed=17, resamples=30)
    assert first == second
    assert first["rmse"]["lower"] <= first["rmse"]["estimate"] <= first["rmse"]["upper"]


def test_paired_bootstrap_difference_has_declared_direction() -> None:
    truth = np.arange(12, dtype=float)
    better = truth + 0.1
    worse = truth + 1.0
    result = paired_bootstrap_difference(truth, better, worse, seed=9, resamples=40)
    assert result["rmse"]["estimate"] < 0
    assert result["mae"]["upper"] < 0


def test_linear_calibration_uses_only_passed_validation_vectors() -> None:
    validation_prediction = np.array([1.0, 2.0, 3.0, 4.0])
    validation_truth = 2.0 * validation_prediction + 3.0
    calibrator = fit_linear_calibrator(validation_truth, validation_prediction)
    np.testing.assert_allclose(calibrator.predict([5.0, 6.0]), [13.0, 15.0])
    assert calibrator.fitted_sample_count == 4


def test_stage4_results_are_not_overwritten() -> None:
    stage4 = ROOT / "outputs/metrics/experiment_results.json"
    assert sha256_file(stage4) == "11386c5013fc69456981be2042f05124ed651a3d49339cba8f9ef025f35b561a"
    assert (ROOT / "outputs/stage5").resolve() not in stage4.resolve().parents
