"""Statistical significance testing for serially correlated financial forecasts."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def block_bootstrap_ci(
    values: np.ndarray,
    block_size: int = 10,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute moving-block bootstrap mean and (1 - alpha) confidence interval."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Input array cannot be empty.")
    b = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / b))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    max_start = n - b + 1
    for i in range(n_bootstrap):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample = np.concatenate([arr[s : s + b] for s in starts])[:n]
        boot_means[i] = np.mean(sample)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), lo, hi


def diebold_mariano_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    max_lag: int = 5,
) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance estimator.

    Tests H0: E[loss_a - loss_b] = 0. Negative DM statistic favors model A.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("Need at least 2 observations for Diebold-Mariano test.")
    d_mean = float(np.mean(d))
    centered = d - d_mean

    gamma0 = float(np.dot(centered, centered) / n)
    var_hac = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var_hac += 2.0 * weight * cov

    var_mean = max(var_hac / n, 1e-12)
    dm_stat = float(d_mean / np.sqrt(var_mean))
    p_value = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return dm_stat, p_value
