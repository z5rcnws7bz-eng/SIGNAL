"""Chronological walk-forward splitting with explicit embargo gaps."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WalkForwardSplit:
    """Indices for a single chronological train/validation fold."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray


def walk_forward_splits(
    dates: np.ndarray,
    n_splits: int = 5,
    val_size: int = 20,
    embargo_days: int = 1,
    min_train_days: int = 60,
) -> Iterator[WalkForwardSplit]:
    """Generate expanding-window chronological splits ordered by unique dates."""
    unique_dates = np.sort(np.unique(dates))
    total_days = len(unique_dates)
    required = min_train_days + embargo_days + val_size
    if total_days < required:
        raise ValueError(f"Need at least {required} unique dates, got {total_days}.")

    step = max((total_days - min_train_days - embargo_days - val_size) // max(n_splits - 1, 1), val_size)
    for fold in range(n_splits):
        train_end_pos = min_train_days + fold * step
        val_start_pos = train_end_pos + embargo_days
        val_end_pos = val_start_pos + val_size
        if val_end_pos > total_days:
            break

        train_dates = unique_dates[:train_end_pos]
        val_dates = unique_dates[val_start_pos:val_end_pos]
        train_idx = np.where(np.isin(dates, train_dates))[0]
        val_idx = np.where(np.isin(dates, val_dates))[0]
        yield WalkForwardSplit(fold=fold, train_idx=train_idx, val_idx=val_idx)
