"""LightGBM forecasting baseline with sliding-window adaptation support."""

from __future__ import annotations

import numpy as np


class LightGBMBaseline:
    """Gradient-boosted tree baseline with optional sliding-window retraining."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.03,
        max_depth: int = 4,
        num_leaves: int = 15,
        min_child_samples: int = 50,
        window_size: int = 10000,
        random_state: int = 42,
    ) -> None:
        import lightgbm as lgb

        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        self.window_size = window_size
        self.model = lgb.LGBMRegressor(**self.params)
        self._X_buf: np.ndarray | None = None
        self._y_buf: np.ndarray | None = None
        self._w_buf: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LightGBMBaseline:
        import lightgbm as lgb

        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self._X_buf = np.asarray(X, dtype=float)[-self.window_size :]
        self._y_buf = np.asarray(y, dtype=float)[-self.window_size :]
        self._w_buf = w[-self.window_size :]

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(self._X_buf, self._y_buf, sample_weight=self._w_buf)
        return self

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LightGBMBaseline:
        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if self._X_buf is None or self._y_buf is None or self._w_buf is None:
            return self.fit(X, y, sample_weight=w)
        return self.fit(
            np.vstack([self._X_buf, np.asarray(X, dtype=float)]),
            np.concatenate([self._y_buf, np.asarray(y, dtype=float)]),
            sample_weight=np.concatenate([self._w_buf, w]),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
