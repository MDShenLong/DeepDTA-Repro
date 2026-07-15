"""Tests for interpretable features and baseline regressors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deepdta_repro.baselines import DummyMeanRegressor, HistGradientBoostingAffinityRegressor, RidgeAffinityRegressor
from deepdta_repro.features import FeatureConfig, build_feature_matrix, protein_composition


def test_dummy_predicts_training_mean_only() -> None:
    model = DummyMeanRegressor().fit([1.0, 2.0, 6.0])
    np.testing.assert_allclose(model.predict(2), [3.0, 3.0])


def test_traditional_features_have_documented_dimension() -> None:
    table = pd.DataFrame(
        {
            "canonical_smiles": ["CCO", "CCO", "CCN"],
            "protein_sequence": ["ACDX", "ACDX", "GGG"],
        }
    )
    config = FeatureConfig(morgan_bits=64)
    features = build_feature_matrix(table, config)
    assert features.shape == (3, 85)
    np.testing.assert_array_equal(features[0], features[1])
    assert np.all(np.isfinite(features))


def test_protein_composition_handles_nonstandard_character() -> None:
    features = protein_composition("AX")
    assert features[0] == pytest.approx(0.5)
    assert features[:-1].sum() == pytest.approx(0.5)


def test_ridge_baseline_fits_finite_predictions() -> None:
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.asarray([1.0, 2.0, 3.0, 4.0])
    model = RidgeAffinityRegressor(alpha=1.0).fit(x, y)
    predictions = model.predict(x)
    assert predictions.shape == y.shape
    assert np.all(np.isfinite(predictions))


def test_hist_gradient_boosting_baseline_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(80, 4))
    labels = features[:, 0] ** 2 + features[:, 1]
    first = HistGradientBoostingAffinityRegressor(max_iter=20, random_state=3).fit(features, labels)
    second = HistGradientBoostingAffinityRegressor(max_iter=20, random_state=3).fit(features, labels)
    np.testing.assert_allclose(first.predict(features), second.predict(features))
