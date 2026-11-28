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


class XGBoostBaseline:
    """XGBoost gradient-boosted tree baseline with sliding-window adaptation."""

    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.03,
        max_depth: int = 5,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        window_size: int = 150000,
        random_state: int = 42,
    ) -> None:
        import xgboost as xgb

        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "tree_method": "hist",
            "random_state": random_state,
            "n_jobs": -1,
        }
        self.window_size = window_size
        self.model = xgb.XGBRegressor(**self.params)
        self._X_buf: np.ndarray | None = None
        self._y_buf: np.ndarray | None = None
        self._w_buf: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> XGBoostBaseline:
        import xgboost as xgb

        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self._X_buf = np.asarray(X, dtype=float)[-self.window_size :]
        self._y_buf = np.asarray(y, dtype=float)[-self.window_size :]
        self._w_buf = w[-self.window_size :]
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(self._X_buf, self._y_buf, sample_weight=self._w_buf)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class LightGBMQuantilePair:
    """Lower/upper LightGBM quantile regressors for Conformalized Quantile Regression (CQR)."""

    def __init__(self, alpha: float = 0.10, n_estimators: int = 100, max_depth: int = 4, random_state: int = 42) -> None:
        import lightgbm as lgb

        common = {
            "objective": "quantile",
            "n_estimators": n_estimators,
            "learning_rate": 0.05,
            "max_depth": max_depth,
            "num_leaves": 15,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        self.low_model = lgb.LGBMRegressor(alpha=alpha / 2.0, **common)
        self.high_model = lgb.LGBMRegressor(alpha=1.0 - alpha / 2.0, **common)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LightGBMQuantilePair:
        self.low_model.fit(X, y, sample_weight=sample_weight)
        self.high_model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_quantiles(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = self.low_model.predict(X)
        hi = self.high_model.predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)
