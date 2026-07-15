"""Deterministic bootstrap inference and validation-only linear calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deepdta_repro.metrics import regression_metrics


@dataclass(frozen=True)
class LinearCalibrator:
    slope: float
    intercept: float
    fitted_sample_count: int

    def predict(self, predictions: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(predictions, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Calibration inputs must be finite")
        return self.slope * values + self.intercept


def fit_linear_calibrator(
    validation_truth: ArrayLike, validation_predictions: ArrayLike
) -> LinearCalibrator:
    """Fit y = a * prediction + b using validation data only."""
    truth = np.asarray(validation_truth, dtype=np.float64)
    predictions = np.asarray(validation_predictions, dtype=np.float64)
    if truth.ndim != 1 or truth.shape != predictions.shape or len(truth) < 2:
        raise ValueError("Validation truth/predictions must be equal non-trivial vectors")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(predictions)):
        raise ValueError("Calibration data must be finite")
    design = np.column_stack([predictions, np.ones(len(predictions))])
    slope, intercept = np.linalg.lstsq(design, truth, rcond=None)[0]
    return LinearCalibrator(float(slope), float(intercept), len(truth))


def _metric_value(name: str, truth: NDArray[np.float64], prediction: NDArray[np.float64]) -> float:
    value = regression_metrics(truth, prediction)[name]
    return np.nan if value is None else float(value)


def bootstrap_metrics(
    truth: ArrayLike,
    predictions: ArrayLike,
    *,
    seed: int,
    resamples: int = 500,
    confidence: float = 0.95,
) -> dict[str, dict[str, float | int | None]]:
    """Return percentile bootstrap intervals for all project regression metrics."""
    y = np.asarray(truth, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1 or len(y) < 2:
        raise ValueError("Bootstrap vectors must be one-dimensional and equal")
    if resamples <= 0 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap configuration")
    rng = np.random.default_rng(seed)
    names = ("rmse", "mae", "r2", "pearson", "spearman", "ci")
    samples = {name: [] for name in names}
    for _ in range(resamples):
        indices = rng.integers(0, len(y), size=len(y))
        for name in names:
            samples[name].append(_metric_value(name, y[indices], p[indices]))
    alpha = (1 - confidence) / 2
    point = regression_metrics(y, p)
    return {
        name: {
            "estimate": point[name],
            "lower": None if np.all(np.isnan(values)) else float(np.nanquantile(values, alpha)),
            "upper": None if np.all(np.isnan(values)) else float(np.nanquantile(values, 1 - alpha)),
            "resamples": resamples,
        }
        for name, values in samples.items()
    }


def paired_bootstrap_difference(
    truth: ArrayLike,
    predictions_a: ArrayLike,
    predictions_b: ArrayLike,
    *,
    seed: int,
    resamples: int = 500,
) -> dict[str, dict[str, float | int | None]]:
    """Bootstrap paired metric differences defined as model A minus model B."""
    y = np.asarray(truth, dtype=np.float64)
    a = np.asarray(predictions_a, dtype=np.float64)
    b = np.asarray(predictions_b, dtype=np.float64)
    if y.shape != a.shape or y.shape != b.shape or y.ndim != 1:
        raise ValueError("Paired bootstrap vectors must share one-dimensional shape")
    rng = np.random.default_rng(seed)
    names = ("rmse", "mae", "r2", "pearson", "spearman", "ci")
    distributions = {name: [] for name in names}
    for _ in range(resamples):
        indices = rng.integers(0, len(y), size=len(y))
        metrics_a = regression_metrics(y[indices], a[indices])
        metrics_b = regression_metrics(y[indices], b[indices])
        for name in names:
            if metrics_a[name] is not None and metrics_b[name] is not None:
                distributions[name].append(float(metrics_a[name]) - float(metrics_b[name]))
    point_a = regression_metrics(y, a)
    point_b = regression_metrics(y, b)
    result = {}
    for name in names:
        values = distributions[name]
        estimate = (
            None
            if point_a[name] is None or point_b[name] is None
            else float(point_a[name]) - float(point_b[name])
        )
        result[name] = {
            "estimate": estimate,
            "lower": None if not values else float(np.quantile(values, 0.025)),
            "upper": None if not values else float(np.quantile(values, 0.975)),
            "resamples": resamples,
        }
    return result
