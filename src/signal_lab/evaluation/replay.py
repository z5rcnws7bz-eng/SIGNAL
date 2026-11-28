"""Chronological sequential replay engine with delayed label feedback and budget tracking."""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import psutil

from signal_lab.adaptation import AdaptationBudget, should_trigger_drift_retrain
from signal_lab.evaluation.metrics import mae, rmse, weighted_zero_mean_r2


class SequentialModel(Protocol):
    """Protocol for models evaluated in the sequential replay loop."""

    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ReplayResult:
    """Outputs and telemetry from a chronological sequential evaluation run."""

    dates: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    weights: np.ndarray
    latencies_ms: np.ndarray
    peak_memory_mb: float
    updates_used: int
    r2_weighted: float
    mae: float
    rmse: float


class SequentialEvaluator:
    """Simulates realistic chronological inference with delayed ground-truth feedback.

    At each unique chronological step (e.g. `date_id`), predictions are generated
    before labels from `t - label_delay_steps` are released for model updates.
    """

    def __init__(
        self,
        label_delay_steps: int = 1,
        drift_threshold: float | None = None,
        scheduled_interval: int | None = None,
    ) -> None:
        if label_delay_steps < 1:
            raise ValueError("label_delay_steps must be >= 1 to prevent same-step leakage.")
        self.label_delay_steps = label_delay_steps
        self.drift_threshold = drift_threshold
        self.scheduled_interval = scheduled_interval

    def run(
        self,
        model: SequentialModel,
        X: np.ndarray,
        y: np.ndarray,
        dates: np.ndarray,
        weights: np.ndarray | None = None,
        budget: AdaptationBudget | None = None,
        drift_scores: dict[int, float] | None = None,
        time_ids: np.ndarray | None = None,
    ) -> ReplayResult:
        """Execute chronological replay over sorted unique dates (and optional intraday time_ids)."""
        w = np.ones(len(y), dtype=float) if weights is None else np.asarray(weights, dtype=float)
        if time_ids is not None:
            # Intraday stepping over (date_id, time_id) pairs for Jane Street responder_6
            step_keys = np.asarray(dates, dtype=np.int64) * 1_000_000 + np.asarray(time_ids, dtype=np.int64)
        else:
            step_keys = np.asarray(dates, dtype=np.int64)
        unique_steps = np.sort(np.unique(step_keys))
        process = psutil.Process(os.getpid())
        peak_rss_mb = process.memory_info().rss / (1024**2)

        y_pred_all = np.empty(len(y), dtype=float)
        latencies_ms: list[float] = []
        pending_feedback: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        active_budget = budget or AdaptationBudget(max_updates=0)

        for step_idx, step_val in enumerate(unique_steps):
            mask = step_keys == step_val
            d = int(dates[mask][0])
            X_step = X[mask]

            t0 = time.perf_counter_ns()
            preds = model.predict(X_step)
            t1 = time.perf_counter_ns()
            latencies_ms.append((t1 - t0) / 1e6)
            y_pred_all[mask] = preds

            # Queue current step's data; it only becomes available after label_delay_steps
            pending_feedback.append((X_step, y[mask], w[mask]))

            if len(pending_feedback) > self.label_delay_steps:
                X_rel, y_rel, w_rel = pending_feedback.popleft()
                should_update = False
                if self.drift_threshold is not None and drift_scores is not None:
                    score = drift_scores.get(d, 0.0)
                    should_update = should_trigger_drift_retrain(score, self.drift_threshold, active_budget)
                elif self.scheduled_interval is not None and (step_idx + 1) % self.scheduled_interval == 0:
                    should_update = active_budget.can_update()

                if should_update and hasattr(model, "partial_fit") and active_budget.consume():
                    model.partial_fit(X_rel, y_rel, sample_weight=w_rel)

            peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024**2))

        return ReplayResult(
            dates=dates,
            y_true=y,
            y_pred=y_pred_all,
            weights=w,
            latencies_ms=np.asarray(latencies_ms, dtype=float),
            peak_memory_mb=float(peak_rss_mb),
            updates_used=active_budget.used_updates,
            r2_weighted=weighted_zero_mean_r2(y, y_pred_all, w),
            mae=mae(y, y_pred_all),
            rmse=rmse(y, y_pred_all),
        )
