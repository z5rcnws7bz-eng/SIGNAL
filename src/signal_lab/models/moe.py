"""Causal regime-conditioned Mixture-of-Experts forecasting model."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class RegimeMixtureOfExperts:
    """Routes predictions between causal Low-Volatility and High-Volatility linear experts."""

    def __init__(self, alpha: float = 5000.0, vol_col_idx: int = 1) -> None:
        self.alpha = alpha
        self.vol_col_idx = vol_col_idx
        self.vol_threshold_: float = 0.0
        self.scaler_low = StandardScaler()
        self.scaler_high = StandardScaler()
        self.expert_low = Ridge(alpha=alpha)
        self.expert_high = Ridge(alpha=alpha)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> RegimeMixtureOfExperts:
        vol = X[:, self.vol_col_idx]
        self.vol_threshold_ = float(np.median(vol))
        low_mask = vol <= self.vol_threshold_
        high_mask = ~low_mask

        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.expert_low.fit(self.scaler_low.fit_transform(X[low_mask]), y[low_mask], sample_weight=w[low_mask])
        if np.any(high_mask):
            self.expert_high.fit(self.scaler_high.fit_transform(X[high_mask]), y[high_mask], sample_weight=w[high_mask])
        else:
            self.expert_high.fit(self.scaler_high.fit_transform(X), y, sample_weight=w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        vol = X[:, self.vol_col_idx]
        low_mask = vol <= self.vol_threshold_
        preds = np.empty(len(X), dtype=float)
        if np.any(low_mask):
            preds[low_mask] = self.expert_low.predict(self.scaler_low.transform(X[low_mask]))
        if np.any(~low_mask):
            preds[~low_mask] = self.expert_high.predict(self.scaler_high.transform(X[~low_mask]))
        return preds
