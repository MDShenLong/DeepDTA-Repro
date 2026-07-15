"""Tests for regression metrics and the concordance-index definition."""

from __future__ import annotations

import numpy as np
import pytest

from deepdta_repro.metrics import concordance_index, regression_metrics


def test_concordance_index_orderings_and_prediction_ties() -> None:
    truth = [1.0, 2.0, 3.0]
    assert concordance_index(truth, [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert concordance_index(truth, [3.0, 2.0, 1.0]) == pytest.approx(0.0)
    assert concordance_index(truth, [2.0, 2.0, 2.0]) == pytest.approx(0.5)


def test_concordance_excludes_equal_true_labels() -> None:
    assert concordance_index([1.0, 1.0, 2.0], [0.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_metrics_perfect_prediction() -> None:
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["pearson"] == pytest.approx(1.0)
    assert metrics["spearman"] == pytest.approx(1.0)
    assert metrics["ci"] == pytest.approx(1.0)


def test_constant_predictions_return_undefined_correlations() -> None:
    metrics = regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert metrics["pearson"] is None
    assert metrics["spearman"] is None
    assert metrics["ci"] == pytest.approx(0.5)


def test_metrics_reject_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([1.0, np.nan], [1.0, 2.0])
