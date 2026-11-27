"""SIGNAL.REGIME: Distribution shift detection and market regime identification."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_drift_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test returning (statistic, p_value)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    res = ks_2samp(ref[np.isfinite(ref)], cur[np.isfinite(cur)])
    return float(res.statistic), float(res.pvalue)
