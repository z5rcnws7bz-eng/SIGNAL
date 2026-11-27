"""SIGNAL (qevora.finance): Adaptive Financial Machine Learning Under Distribution Shift."""

__version__ = "0.1.0"

from signal_lab.evaluation.metrics import (
    empirical_coverage,
    mae,
    mean_interval_width,
    rank_ic,
    rmse,
    weighted_zero_mean_r2,
)
from signal_lab.evaluation.splits import WalkForwardSplit, walk_forward_splits

__all__ = [
    "WalkForwardSplit",
    "__version__",
    "empirical_coverage",
    "mae",
    "mean_interval_width",
    "rank_ic",
    "rmse",
    "walk_forward_splits",
    "weighted_zero_mean_r2",
]
