"""Jane Street Dataset A v2: Causal lagged responders + Ridge/LightGBM ensemble."""

from __future__ import annotations

import numpy as np
import polars as pl

from signal_lab.adaptation import AdaptationBudget
from signal_lab.evaluation import (
    SequentialEvaluator,
    diebold_mariano_test,
    log_experiment_run,
    rank_ic,
)
from signal_lab.evaluation.metrics import weighted_zero_mean_r2
from signal_lab.features import add_lagged_responder_features
from signal_lab.models import RidgeBaseline
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index


def load_js_with_lags(
    path: str = "data/raw/jane_street/train.parquet/partition_id=0/part-0.parquet",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    feat_cols = [f"feature_{i:02d}" for i in range(79)]
    resp_cols = ["responder_0", "responder_3", "responder_6", "responder_7", "responder_8"]
    df = (
        pl.scan_parquet(path)
        .select(["date_id", "time_id", "symbol_id", "weight", *feat_cols, *resp_cols])
        .with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in feat_cols])
        .sort(["date_id", "time_id", "symbol_id"])
        .collect()
    )
    df = add_lagged_responder_features(df, responder_cols=resp_cols, lag_days=1)
    lag_cols = [c for c in df.columns if "_lag1_" in c]
    all_feats = feat_cols + lag_cols

    X = df.select(all_feats).to_numpy().astype(np.float32)
    y = df["responder_6"].to_numpy().astype(np.float64)
    w = df["weight"].to_numpy().astype(np.float64)
    dates = df["date_id"].to_numpy().astype(np.int64)
    return X, y, w, dates, all_feats


def main() -> None:
    X, y, w, dates, all_feats = load_js_with_lags()
    train_mask = dates < 100
    val_mask = (dates >= 100) & (dates < 145)
    hold_mask = dates >= 145

    X_tr, y_tr, w_tr = X[train_mask], y[train_mask], w[train_mask]
    X_val, y_val, w_val, d_val = X[val_mask], y[val_mask], w[val_mask], dates[val_mask]
    X_hold, y_hold, w_hold, d_hold = X[hold_mask], y[hold_mask], w[hold_mask], dates[hold_mask]

    ref_disp = np.array([float(np.std(X_tr[dates[train_mask] == d, 6])) for d in np.unique(dates[train_mask])])
    val_days = np.sort(np.unique(d_val))
    drift_scores: dict[int, float] = {}
    recent: list[float] = []
    for d in val_days:
        recent.append(float(np.std(X_val[d_val == d, 6])))
        drift_scores[int(d)] = (
            population_stability_index(ref_disp, np.asarray(recent[-15:])) if len(recent) >= 15 else 0.0
        )

    tr_slice = slice(-250_000, None)
    ridge = RidgeBaseline(alpha=1000.0).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice])
    lgb_static = LightGBMBaseline(n_estimators=120, max_depth=5, num_leaves=31, window_size=150_000).fit(
        X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]
    )
    lgb_drift = LightGBMBaseline(n_estimators=120, max_depth=5, num_leaves=31, window_size=150_000).fit(
        X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]
    )

    res_ridge = SequentialEvaluator(1).run(ridge, X_val, y_val, d_val, weights=w_val)
    res_lgb_s = SequentialEvaluator(1).run(lgb_static, X_val, y_val, d_val, weights=w_val)
    res_lgb_d = SequentialEvaluator(1, drift_threshold=0.35).run(
        lgb_drift, X_val, y_val, d_val, weights=w_val, budget=AdaptationBudget(8), drift_scores=drift_scores
    )
    blend_val = 0.5 * res_ridge.y_pred + 0.5 * res_lgb_d.y_pred
    r2_blend = weighted_zero_mean_r2(y_val, blend_val, w_val)
    ric_blend = rank_ic(y_val, blend_val)

    print(f"[EMPIRICAL] JS v2 (79 features + 10 causal lag1 responders = {len(all_feats)} features):")
    for name, res in [("StaticRidge+Lag1", res_ridge), ("StaticLGBM+Lag1", res_lgb_s), ("DriftLGBM+Lag1", res_lgb_d)]:
        print(f"  VAL {name:<18s} | R_w^2={res.r2_weighted:+.5f} | RankIC={rank_ic(y_val, res.y_pred):+.4f} | upd={res.updates_used}")
        log_experiment_run(
            run_id=f"js_v2_val_{name.lower().replace('+', '_')}",
            model_name=name,
            dataset_name="jane_street_partition_0_v2_lags",
            metrics={"r2_weighted": res.r2_weighted, "rank_ic": rank_ic(y_val, res.y_pred), "rmse": res.rmse},
            is_synthetic=False,
        )
    print(f"  VAL {'Blend50(Ridge+DriftLGB)':<18s} | R_w^2={r2_blend:+.5f} | RankIC={ric_blend:+.4f}")

    dm, p_val = diebold_mariano_test(
        w_val * (blend_val - y_val) ** 2,
        w_val * (res_ridge.y_pred - y_val) ** 2,
        max_lag=5,
    )
    print(f"[EMPIRICAL] JS v2 DM(Blend50 vs StaticRidge+Lag1): stat={dm:.3f}, p={p_val:.4f}")

    # Locked Holdout (date_id 145..169)
    pre_slice = slice(-250_000, None)
    r_hold = RidgeBaseline(1000.0).fit(X[dates < 145][pre_slice], y[dates < 145][pre_slice], w[dates < 145][pre_slice])
    l_hold = LightGBMBaseline(n_estimators=120, max_depth=5, num_leaves=31, window_size=150_000).fit(
        X[dates < 145][pre_slice], y[dates < 145][pre_slice], w[dates < 145][pre_slice]
    )
    p_r = SequentialEvaluator(1).run(r_hold, X_hold, y_hold, d_hold, weights=w_hold).y_pred
    p_l = SequentialEvaluator(1).run(l_hold, X_hold, y_hold, d_hold, weights=w_hold).y_pred
    p_b = 0.5 * p_r + 0.5 * p_l
    print(
        f"[EMPIRICAL] JS v2 Locked Holdout (145..169) | "
        f"Ridge={weighted_zero_mean_r2(y_hold, p_r, w_hold):+.5f} | "
        f"LGBM={weighted_zero_mean_r2(y_hold, p_l, w_hold):+.5f} | "
        f"Blend50={weighted_zero_mean_r2(y_hold, p_b, w_hold):+.5f} (RankIC={rank_ic(y_hold, p_b):+.4f})"
    )


if __name__ == "__main__":
    main()
