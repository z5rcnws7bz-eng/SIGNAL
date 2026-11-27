"""Evaluation metrics, chronological splits, sequential replay, stats, and logging."""

from signal_lab.evaluation.experiment_log import log_experiment_run
from signal_lab.evaluation.metrics import (
    empirical_coverage,
    mae,
    mean_interval_width,
    rank_ic,
    rmse,
    weighted_zero_mean_r2,
)
from signal_lab.evaluation.replay import ReplayResult, SequentialEvaluator
from signal_lab.evaluation.splits import WalkForwardSplit, walk_forward_splits
from signal_lab.evaluation.stats import block_bootstrap_ci, diebold_mariano_test

__all__ = [
    "ReplayResult",
    "SequentialEvaluator",
    "WalkForwardSplit",
    "block_bootstrap_ci",
    "diebold_mariano_test",
    "empirical_coverage",
    "log_experiment_run",
    "mae",
    "mean_interval_width",
    "rank_ic",
    "rmse",
    "walk_forward_splits",
    "weighted_zero_mean_r2",
]
