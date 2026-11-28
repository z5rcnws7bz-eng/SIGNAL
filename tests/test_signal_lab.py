"""Unit tests for SIGNAL evaluation metrics, splits, uncertainty, and selective prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from signal_lab.adaptation import AdaptationBudget
from signal_lab.decision import selective_risk_coverage
from signal_lab.evaluation import (
    SequentialEvaluator,
    block_bootstrap_ci,
    diebold_mariano_test,
    empirical_coverage,
    log_experiment_run,
    walk_forward_splits,
    weighted_zero_mean_r2,
)
from signal_lab.models import EWMARidgeBaseline, OnlineSGDBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)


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


def test_ewma_ridge_and_sequential_evaluator_delayed_labels() -> None:
    rng = np.random.default_rng(7)
    n_days = 12
    dates = np.repeat(np.arange(n_days), 5)
    X = rng.normal(size=(n_days * 5, 3))
    y = 0.6 * X[:, 0] + 0.05 * rng.normal(size=n_days * 5)

    model = EWMARidgeBaseline(alpha=1.0, decay=0.95).fit(X[:15], y[:15])
    evaluator = SequentialEvaluator(label_delay_steps=1, scheduled_interval=2)
    budget = AdaptationBudget(max_updates=3)
    res = evaluator.run(model, X[15:], y[15:], dates[15:], budget=budget)

    assert res.y_pred.shape == y[15:].shape
    assert res.updates_used == 3
    assert res.r2_weighted > 0.7
    assert np.all(res.latencies_ms >= 0.0)
    assert res.peak_memory_mb > 0.0


def test_volatility_normalized_aci_and_stats_and_logger(tmp_path: Path) -> None:
    residuals = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    scales = np.array([0.5, 0.5, 1.0, 1.0, 2.0])
    scores = volatility_normalized_scores(residuals, scales)
    assert scores.shape == residuals.shape

    aci = AdaptiveConformalPredictor(alpha=0.20, gamma=0.05)
    lo, hi = aci.normalized_interval(0.0, scores, current_scale=2.0)
    assert lo < 0.0 < hi

    mean, ci_lo, ci_hi = block_bootstrap_ci(np.ones(40), block_size=5, n_bootstrap=50)
    assert mean == pytest.approx(1.0)
    assert ci_lo <= mean <= ci_hi

    dm_stat, p_val = diebold_mariano_test(np.ones(50) * 0.1, np.ones(50) * 0.5)
    assert dm_stat < 0.0
    assert p_val < 0.05

    log_path = log_experiment_run(
        run_id="test_run",
        model_name="EWMARidgeBaseline",
        dataset_name="synthetic",
        metrics={"r2": 0.85},
        output_dir=tmp_path,
        is_synthetic=True,
    )
    assert log_path.exists()


def test_regime_stratified_rmse_and_moe() -> None:
    from signal_lab.evaluation.metrics import regime_stratified_rmse
    from signal_lab.models.moe import RegimeMixtureOfExperts

    rng = np.random.default_rng(11)
    X = rng.normal(size=(100, 3))
    X[:, 1] = np.abs(X[:, 1])  # causal vol proxy
    y = np.where(X[:, 1] <= np.median(X[:, 1]), 0.8 * X[:, 0], -0.8 * X[:, 0]) + 0.05 * rng.normal(size=100)

    moe = RegimeMixtureOfExperts(alpha=1.0, vol_col_idx=1).fit(X[:70], y[:70])
    preds = moe.predict(X[70:])
    regimes = np.where(X[70:, 1] <= moe.vol_threshold_, "low_vol", "high_vol")
    strat = regime_stratified_rmse(y[70:], preds, regimes)
    assert "worst_regime_rmse" in strat
    assert strat["worst_regime_rmse"] < 0.5


def test_intraday_sequential_replay_and_neural_baselines() -> None:
    from signal_lab.models.neural import GRUBaseline, MLPBaseline, PatchTSTBaseline

    rng = np.random.default_rng(19)
    dates = np.repeat(np.array([1, 2, 3, 4]), 6)
    time_ids = np.tile(np.array([0, 0, 1, 1, 2, 2]), 4)
    X = rng.normal(size=(24, 8)).astype(np.float32)
    y = 0.4 * X[:, 0] + 0.05 * rng.normal(size=24)

    for cls in (MLPBaseline, GRUBaseline, PatchTSTBaseline):
        model = cls(epochs=2).fit(X[:12], y[:12])
        res = SequentialEvaluator(label_delay_steps=1).run(model, X[12:], y[12:], dates[12:], time_ids=time_ids[12:])
        assert res.y_pred.shape == (12,)
        assert len(res.latencies_ms) == 6  # 2 days * 3 time_ids


def test_add_lagged_responder_features_strictly_causal() -> None:
    import polars as pl

    from signal_lab.features import add_lagged_responder_features

    df = pl.DataFrame(
        {
            "date_id": [0, 0, 1, 1],
            "time_id": [0, 1, 0, 1],
            "symbol_id": [1, 1, 1, 1],
            "responder_6": [1.0, 3.0, 100.0, 200.0],
        }
    )
    out = add_lagged_responder_features(df, responder_cols=("responder_6",), lag_days=1)
    # date_id=0 has no prior day -> 0.0; date_id=1 must see date_id=0 mean (2.0) and last (3.0), never 100/200
    assert out.filter(pl.col("date_id") == 0)["responder_6_lag1_dmean"].to_list() == [0.0, 0.0]
    assert out.filter(pl.col("date_id") == 1)["responder_6_lag1_dmean"].to_list() == [2.0, 2.0]
    assert out.filter(pl.col("date_id") == 1)["responder_6_lag1_dlast"].to_list() == [3.0, 3.0]


def test_cross_sectional_xgboost_and_row_cqr() -> None:
    import polars as pl

    from signal_lab.features import add_cross_sectional_and_time_features
    from signal_lab.models.tree import LightGBMQuantilePair, XGBoostBaseline
    from signal_lab.uncertainty import ConformalizedQuantileACI, cqr_conformity_scores

    df = pl.DataFrame(
        {
            "date_id": [0, 0, 0, 1, 1, 1],
            "time_id": [0, 0, 0, 100, 100, 100],
            "feature_00": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    cs = add_cross_sectional_and_time_features(df, feature_cols=("feature_00",))
    assert "time_sin" in cs.columns and "feature_00_cs_z" in cs.columns
    # Cross-sectional z-scores should have ~0 mean within each (date_id, time_id)
    assert abs(cs.filter(pl.col("date_id") == 1)["feature_00_cs_z"].mean()) < 1e-5

    rng = np.random.default_rng(23)
    X = rng.normal(size=(120, 4))
    y = 0.5 * X[:, 0] + 0.2 * rng.normal(size=120)
    xgb = XGBoostBaseline(n_estimators=10, max_depth=3).fit(X[:80], y[:80])
    assert xgb.predict(X[80:]).shape == (40,)

    qp = LightGBMQuantilePair(alpha=0.10, n_estimators=20, max_depth=3).fit(X[:80], y[:80])
    lo_c, hi_c = qp.predict_quantiles(X[80:100])
    scores = cqr_conformity_scores(y[80:100], lo_c, hi_c)
    cqr = ConformalizedQuantileACI(alpha=0.10, gamma=0.05)
    lo_t, hi_t = qp.predict_quantiles(X[100:101])
    i_lo, i_hi = cqr.cqr_interval(float(lo_t[0]), float(hi_t[0]), scores)
    assert i_lo <= i_hi
