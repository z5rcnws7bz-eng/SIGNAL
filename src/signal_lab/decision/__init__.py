"""SIGNAL.DECISION: Selective prediction, abstention, and risk-coverage evaluation."""

from __future__ import annotations

import numpy as np


def selective_risk_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    coverages: list[float] | tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> list[dict[str, float]]:
    """Evaluate MSE and MAE across coverage levels by abstaining on highest-uncertainty points."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    unc = np.asarray(uncertainty, dtype=float)
    order = np.argsort(unc)  # lowest uncertainty first

    results: list[dict[str, float]] = []
    n = len(yt)
    for cov in coverages:
        k = max(int(np.floor(cov * n)), 1)
        idx = order[:k]
        err = yt[idx] - yp[idx]
        results.append(
            {
                "coverage": float(k / n),
                "n_kept": float(k),
                "mse": float(np.mean(err**2)),
                "mae": float(np.mean(np.abs(err))),
            }
        )
    return results
