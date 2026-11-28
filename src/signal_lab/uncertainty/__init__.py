"""SIGNAL.TRUST: Split conformal prediction and Adaptive Conformal Inference (ACI)."""

from __future__ import annotations

import numpy as np


def split_conformal_quantile(residuals: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample split conformal quantile at miscoverage level alpha."""
    abs_res = np.abs(np.asarray(residuals, dtype=float))
    n = abs_res.size
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    level = min(max(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0), 1.0)
    return float(np.quantile(abs_res, level, method="higher"))


def volatility_normalized_scores(
    residuals: np.ndarray,
    local_scale: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize absolute residuals by causal local volatility estimates."""
    abs_res = np.abs(np.asarray(residuals, dtype=float))
    scale = np.maximum(np.asarray(local_scale, dtype=float), eps)
    return abs_res / scale


class AdaptiveConformalPredictor:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) for nonstationary streams."""

    def __init__(self, alpha: float = 0.10, gamma: float = 0.05) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        self.target_alpha = alpha
        self.alpha_t = alpha
        self.gamma = gamma

    def update(self, y_true: float, lower: float, upper: float) -> float:
        """Update effective miscoverage level alpha_t after observing delayed outcome."""
        err_t = float(y_true < lower or y_true > upper)
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.target_alpha - err_t), 0.001, 0.999))
        return self.alpha_t

    def interval(self, y_pred: float, calibration_residuals: np.ndarray) -> tuple[float, float]:
        """Construct prediction interval [lower, upper] using current alpha_t."""
        q = split_conformal_quantile(calibration_residuals, alpha=self.alpha_t)
        return float(y_pred - q), float(y_pred + q)

    def normalized_interval(
        self,
        y_pred: float,
        normalized_scores: np.ndarray,
        current_scale: float,
        eps: float = 1e-6,
    ) -> tuple[float, float]:
        """Construct heteroskedastic interval scaled by causal local volatility."""
        q_norm = split_conformal_quantile(normalized_scores, alpha=self.alpha_t)
        half_width = q_norm * max(float(current_scale), eps)
        return float(y_pred - half_width), float(y_pred + half_width)


def cqr_conformity_scores(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> np.ndarray:
    """Compute Conformalized Quantile Regression (Romano et al., 2019) nonconformity scores."""
    yt = np.asarray(y_true, dtype=float)
    return np.maximum(np.asarray(q_low, dtype=float) - yt, yt - np.asarray(q_high, dtype=float))


class ConformalizedQuantileACI(AdaptiveConformalPredictor):
    """Row-level Conformalized Quantile Regression with Adaptive Conformal Inference."""

    def cqr_interval(
        self,
        q_low: float,
        q_high: float,
        calibration_scores: np.ndarray,
    ) -> tuple[float, float]:
        """Return calibrated [q_low - q, q_high + q] interval using current alpha_t."""
        q = float(np.quantile(calibration_scores, min(max(1.0 - self.alpha_t, 0.0), 1.0), method="higher"))
        return float(q_low - q), float(q_high + q)
