"""Official Jane Street weighted zero-mean R^2 and uncertainty/forecasting metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def weighted_zero_mean_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Compute Jane Street's official weighted zero-mean R^2 metric.

    R_w^2 = 1 - sum(w_i * (y_i - y_hat_i)^2) / sum(w_i * y_i^2)
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    w = np.ones_like(yt) if weights is None else np.asarray(weights, dtype=float)

    denom = float(np.sum(w * (yt**2)))
    if denom <= 0.0:
        raise ValueError("Weighted sum of squared targets must be strictly positive.")
    num = float(np.sum(w * ((yt - yp) ** 2)))
    return 1.0 - (num / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank information coefficient."""
    corr, _ = spearmanr(y_true, y_pred)
    return 0.0 if np.isnan(corr) else float(corr)


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of ground-truth observations falling inside [lower, upper]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean width of prediction intervals."""
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def regime_stratified_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regime_labels: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE per regime label and worst-regime RMSE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    reg = np.asarray(regime_labels)
    out: dict[str, float] = {}
    for label in np.unique(reg):
        mask = reg == label
        out[str(label)] = rmse(yt[mask], yp[mask])
    out["worst_regime_rmse"] = max(out.values()) if out else 0.0
    return out
