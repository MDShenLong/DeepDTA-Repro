"""Dummy and fixed-hyperparameter traditional affinity baselines."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DummyMeanRegressor:
    """Predict the training-label mean for every sample."""

    def __init__(self) -> None:
        self.mean_: float | None = None

    def fit(self, y: ArrayLike) -> "DummyMeanRegressor":
        values = np.asarray(y, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("Training labels must be a finite non-empty vector")
        self.mean_ = float(values.mean())
        return self

    def predict(self, sample_count: int) -> NDArray[np.float64]:
        if self.mean_ is None:
            raise RuntimeError("DummyMeanRegressor must be fitted before prediction")
        if sample_count < 0:
            raise ValueError("sample_count must not be negative")
        return np.full(sample_count, self.mean_, dtype=np.float64)


class RidgeAffinityRegressor:
    """Standardized Ridge model with fixed alpha selected before test access."""

    def __init__(self, *, alpha: float = 10.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def fit(self, features: ArrayLike, labels: ArrayLike) -> "RidgeAffinityRegressor":
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("Features and labels have incompatible shapes")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Features and labels must be finite")
        self.pipeline.fit(x, y)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(features, dtype=np.float32)
        predictions = np.asarray(self.pipeline.predict(values), dtype=np.float64)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("Ridge produced non-finite predictions")
        return predictions

    def parameters(self) -> dict[str, float | str]:
        return {
            "estimator": "Ridge",
            "alpha": self.alpha,
            "scaler": "StandardScaler",
        }


class HistGradientBoostingAffinityRegressor:
    """CPU-friendly nonlinear baseline with preregistered fixed parameters."""

    def __init__(self, *, learning_rate: float = 0.08, max_iter: int = 150,
                 max_leaf_nodes: int = 31, l2_regularization: float = 1.0,
                 random_state: int = 2025) -> None:
        if learning_rate <= 0 or max_iter <= 0 or max_leaf_nodes < 2 or l2_regularization < 0:
            raise ValueError("Invalid HistGradientBoosting parameters")
        self.estimator = HistGradientBoostingRegressor(
            learning_rate=learning_rate, max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes, l2_regularization=l2_regularization,
            early_stopping=False, random_state=random_state,
        )

    def fit(self, features: ArrayLike, labels: ArrayLike) -> "HistGradientBoostingAffinityRegressor":
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("Features and labels have incompatible shapes")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Features and labels must be finite")
        self.estimator.fit(x, y)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        predictions = np.asarray(self.estimator.predict(np.asarray(features, dtype=np.float32)), dtype=np.float64)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("HistGradientBoosting produced non-finite predictions")
        return predictions
