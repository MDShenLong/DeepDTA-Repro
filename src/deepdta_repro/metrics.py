"""Regression metrics with explicit constant-input and finite-value handling."""

from __future__ import annotations

import math
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MetricValue: TypeAlias = float | None


def _validated_vectors(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    truth = np.asarray(y_true, dtype=np.float64)
    predictions = np.asarray(y_pred, dtype=np.float64)
    if truth.ndim != 1 or predictions.ndim != 1 or truth.shape != predictions.shape:
        raise ValueError("y_true and y_pred must be one-dimensional vectors of equal shape")
    if truth.size < 2:
        raise ValueError("At least two observations are required")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(predictions)):
        raise ValueError("Metrics require finite values")
    return truth, predictions


def concordance_index(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute CI efficiently, excluding equal true-label pairs.

    A correctly ordered prediction contributes 1, a tied prediction 0.5, and an
    incorrectly ordered prediction 0. Equal observed labels are not comparable.
    """
    truth, predictions = _validated_vectors(y_true, y_pred)
    prediction_values = np.unique(predictions)
    ranks = np.searchsorted(prediction_values, predictions) + 1
    tree = np.zeros(len(prediction_values) + 1, dtype=np.int64)

    def query(position: int) -> int:
        total = 0
        while position > 0:
            total += int(tree[position])
            position -= position & -position
        return total

    def add(position: int) -> None:
        while position < len(tree):
            tree[position] += 1
            position += position & -position

    order = np.argsort(truth, kind="stable")
    comparable = 0
    concordant = 0
    tied_prediction = 0
    previous_count = 0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and truth[order[end]] == truth[order[start]]:
            end += 1
        for position in order[start:end]:
            rank = int(ranks[position])
            lower = query(rank - 1)
            lower_or_equal = query(rank)
            concordant += lower
            tied_prediction += lower_or_equal - lower
            comparable += previous_count
        for position in order[start:end]:
            add(int(ranks[position]))
        previous_count += end - start
        start = end
    if comparable == 0:
        raise ValueError("Concordance index is undefined when all true labels are equal")
    return (concordant + 0.5 * tied_prediction) / comparable


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, MetricValue]:
    truth, predictions = _validated_vectors(y_true, y_pred)
    mse = float(mean_squared_error(truth, predictions))
    truth_constant = bool(np.all(truth == truth[0]))
    prediction_constant = bool(np.all(predictions == predictions[0]))
    pearson: MetricValue = None
    spearman: MetricValue = None
    if not truth_constant and not prediction_constant:
        pearson = float(pearsonr(truth, predictions).statistic)
        spearman = float(spearmanr(truth, predictions).statistic)
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(mean_absolute_error(truth, predictions)),
        "r2": None if truth_constant else float(r2_score(truth, predictions)),
        "pearson": pearson,
        "spearman": spearman,
        "ci": None if truth_constant else float(concordance_index(truth, predictions)),
    }
