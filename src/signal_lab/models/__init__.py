"""SIGNAL.FORECAST: Statistical, tabular, and incremental forecasting baselines."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler


class ZeroBaseline:
    """Official zero-prediction baseline corresponding to R_w^2 = 0."""

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> ZeroBaseline:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class RidgeBaseline:
    """Standardized L2-regularized linear forecasting baseline."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> RidgeBaseline:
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

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> OnlineSGDBaseline:
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y, sample_weight=sample_weight)
        self._is_fitted = True
        return self

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> OnlineSGDBaseline:
        if not self._is_fitted:
            return self.fit(X, y, sample_weight=sample_weight)
        X_scaled = self.scaler.transform(X)
        self.model.partial_fit(X_scaled, y, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))


class EWMARidgeBaseline:
    """Exponentially weighted forgetting-factor Ridge baseline for nonstationary streams."""

    def __init__(self, alpha: float = 1.0, decay: float = 0.98, window_size: int = 2000) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1].")
        self.alpha = alpha
        self.decay = decay
        self.window_size = window_size
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)
        self._X_buf: np.ndarray | None = None
        self._y_buf: np.ndarray | None = None
        self._w_buf: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> EWMARidgeBaseline:
        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self._X_buf = np.asarray(X, dtype=float)[-self.window_size :]
        self._y_buf = np.asarray(y, dtype=float)[-self.window_size :]
        self._w_buf = w[-self.window_size :]

        n = len(self._y_buf)
        exp_weights = self.decay ** np.arange(n - 1, -1, -1, dtype=float)
        combined_w = self._w_buf * exp_weights
        X_scaled = self.scaler.fit_transform(self._X_buf)
        self.model.fit(X_scaled, self._y_buf, sample_weight=combined_w)
        return self

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> EWMARidgeBaseline:
        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if self._X_buf is None or self._y_buf is None or self._w_buf is None:
            return self.fit(X, y, sample_weight=w)
        X_new = np.vstack([self._X_buf, np.asarray(X, dtype=float)])
        y_new = np.concatenate([self._y_buf, np.asarray(y, dtype=float)])
        w_new = np.concatenate([self._w_buf, w])
        return self.fit(X_new, y_new, sample_weight=w_new)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))
