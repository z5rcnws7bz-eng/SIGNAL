"""SIGNAL.FORECAST: Statistical, tabular, and incremental forecasting baselines."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler


class ZeroBaseline:
    """Official zero-prediction baseline corresponding to R_w^2 = 0."""

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ZeroBaseline":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class RidgeBaseline:
    """Standardized L2-regularized linear forecasting baseline."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RidgeBaseline":
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))


class OnlineSGDBaseline:
    """Incremental linear model supporting budget-aware online updates."""

    def __init__(self, alpha: float = 1e-4, eta0: float = 0.01, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = SGDRegressor(
            alpha=alpha,
            learning_rate="invscaling",
            eta0=eta0,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "OnlineSGDBaseline":
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y, sample_weight=sample_weight)
        self._is_fitted = True
        return self

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "OnlineSGDBaseline":
        if not self._is_fitted:
            return self.fit(X, y, sample_weight=sample_weight)
        X_scaled = self.scaler.transform(X)
        self.model.partial_fit(X_scaled, y, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))
