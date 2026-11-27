"""Unit tests for SIGNAL evaluation metrics, splits, uncertainty, and selective prediction."""

from __future__ import annotations

import numpy as np
import pytest

from signal_lab.decision import selective_risk_coverage
from signal_lab.evaluation.metrics import empirical_coverage, weighted_zero_mean_r2
from signal_lab.evaluation.splits import walk_forward_splits
from signal_lab.models import OnlineSGDBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.uncertainty import AdaptiveConformalPredictor, split_conformal_quantile


def test_weighted_zero_mean_r2_zero_baseline() -> None:
    y = np.array([1.0, -2.0, 0.5, 1.5])
    w = np.array([1.0, 2.0, 1.0, 0.5])
    y_hat = np.zeros_like(y)
    assert weighted_zero_mean_r2(y, y_hat, w) == pytest.approx(0.0)


def test_weighted_zero_mean_r2_perfect_prediction() -> None:
    y = np.array([1.0, -2.0, 0.5])
    w = np.array([1.0, 2.0, 1.0])
    assert weighted_zero_mean_r2(y, y, w) == pytest.approx(1.0)


def test_walk_forward_splits_strictly_chronological_with_embargo() -> None:
    dates = np.repeat(np.arange(120), 3)
    splits = list(walk_forward_splits(dates, n_splits=3, val_size=10, embargo_days=2, min_train_days=50))
    assert len(splits) == 3
    for s in splits:
        max_train_date = dates[s.train_idx].max()
        min_val_date = dates[s.val_idx].min()
        assert min_val_date - max_train_date >= 3  # embargo_days=2 => gap >= 3


def test_split_conformal_and_aci_update() -> None:
    residuals = np.linspace(0.1, 1.0, 100)
    q = split_conformal_quantile(residuals, alpha=0.10)
    assert 0.85 <= q <= 1.0

    aci = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    lo, hi = aci.interval(0.0, residuals)
    assert lo < 0.0 < hi
    # Miscoverage should decrease alpha_t
    new_alpha = aci.update(y_true=10.0, lower=lo, upper=hi)
    assert new_alpha < 0.10


def test_baselines_and_selective_risk_coverage() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 4))
    y = 0.5 * X[:, 0] + 0.1 * rng.normal(size=120)

    zero = ZeroBaseline().fit(X, y)
    ridge = RidgeBaseline(alpha=1.0).fit(X[:80], y[:80])
    sgd = OnlineSGDBaseline().fit(X[:80], y[:80])

    assert np.allclose(zero.predict(X[80:]), 0.0)
    pred = ridge.predict(X[80:])
    assert weighted_zero_mean_r2(y[80:], pred) > 0.5
    assert sgd.partial_fit(X[80:90], y[80:90]).predict(X[90:]).shape == (30,)

    unc = np.abs(pred - y[80:])
    rc = selective_risk_coverage(y[80:], pred, unc, coverages=(1.0, 0.5))
    assert rc[1]["mse"] <= rc[0]["mse"]
    assert empirical_coverage(y[80:], pred - 1.0, pred + 1.0) > 0.5
