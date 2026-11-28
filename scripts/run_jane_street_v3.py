"""Jane Street v3: Multi-partition (0..2), cross-sectional z-scores, Huber MLP, XGBoost, and Row-Level CQR+ACI."""

from __future__ import annotations

import numpy as np
import polars as pl

from signal_lab.decision import selective_risk_coverage
from signal_lab.evaluation import (
    SequentialEvaluator,
    empirical_coverage,
    log_experiment_run,
    mean_interval_width,
    rank_ic,
)
from signal_lab.evaluation.metrics import weighted_zero_mean_r2
from signal_lab.features import add_cross_sectional_and_time_features, add_lagged_responder_features
from signal_lab.models import RidgeBaseline
from signal_lab.models.neural import MLPBaseline
from signal_lab.models.tree import LightGBMBaseline, LightGBMQuantilePair, XGBoostBaseline
from signal_lab.uncertainty import ConformalizedQuantileACI, cqr_conformity_scores


def load_multi_partition_js(
    glob_pattern: str = "data/raw/jane_street/train.parquet/partition_id=[012]/part-0.parquet",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stream partitions 0..2 with Polars, keeping top features + cross-sectional z-scores + lag1."""
    feat_cols = [f"feature_{i:02d}" for i in range(79)]
    cs_subset = [f"feature_{i:02d}" for i in range(12)]
    resp_cols = ["responder_0", "responder_3", "responder_6", "responder_7", "responder_8"]

    df = (
        pl.scan_parquet(glob_pattern)
        .select(["date_id", "time_id", "symbol_id", "weight", *feat_cols, *resp_cols])
        .with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in feat_cols])
        .sort(["date_id", "time_id", "symbol_id"])
        .collect()
    )
    df = add_lagged_responder_features(df, responder_cols=resp_cols, lag_days=1)
    df = add_cross_sectional_and_time_features(df, feature_cols=cs_subset)

    extra_cols = [c for c in df.columns if "_lag1_" in c or c.endswith("_cs_z")] + ["time_sin", "time_cos"]
    all_feats = feat_cols + extra_cols

    X = df.select(all_feats).to_numpy().astype(np.float32)
    y = df["responder_6"].to_numpy().astype(np.float64)
    w = df["weight"].to_numpy().astype(np.float64)
    dates = df["date_id"].to_numpy().astype(np.int64)
    return X, y, w, dates, all_feats


def main() -> None:
    X, y, w, dates, all_feats = load_multi_partition_js()
    max_d = int(dates.max())
    val_start = int(0.65 * max_d)
    hold_start = int(0.85 * max_d)

    tr_mask = dates < val_start
    val_mask = (dates >= val_start) & (dates < hold_start)
    hold_mask = dates >= hold_start

    # Bound training memory within 16 GB RAM
    tr_slice = slice(-400_000, None)
    X_tr, y_tr, w_tr = X[tr_mask][tr_slice], y[tr_mask][tr_slice], w[tr_mask][tr_slice]
    X_val, y_val, w_val, d_val = X[val_mask], y[val_mask], w[val_mask], dates[val_mask]
    X_hold, y_hold, w_hold, d_hold = X[hold_mask], y[hold_mask], w[hold_mask], dates[hold_mask]

    print(
        f"[EMPIRICAL] JS v3 Multi-Partition (0..2, max_date={max_d}, feats={len(all_feats)}) | "
        f"train={len(y_tr)}, val={len(y_val)}, holdout={len(y_hold)}"
    )

    ridge = RidgeBaseline(alpha=2000.0).fit(X_tr, y_tr, w_tr)
    lgbm = LightGBMBaseline(n_estimators=120, max_depth=5, num_leaves=31, window_size=400_000).fit(X_tr, y_tr, w_tr)
    xgb = XGBoostBaseline(n_estimators=120, max_depth=5, window_size=400_000).fit(X_tr, y_tr, w_tr)
    mlp = MLPBaseline(hidden_dim=64, epochs=6).fit(X_tr, y_tr, w_tr)

    val_preds = {}
    for name, mdl in [("Ridge", ridge), ("LightGBM", lgbm), ("XGBoost", xgb), ("HuberMLP", mlp)]:
        res = SequentialEvaluator(1).run(mdl, X_val, y_val, d_val, weights=w_val)
        val_preds[name] = res.y_pred
        ric = rank_ic(y_val, res.y_pred)
        print(f"  VAL {name:<12s} | R_w^2={res.r2_weighted:+.5f} | RankIC={ric:+.4f} | mem={res.peak_memory_mb:.1f}MB")
        log_experiment_run(
            run_id=f"js_v3_val_{name.lower()}",
            model_name=name,
            dataset_name="jane_street_p012_v3",
            metrics={"r2_weighted": res.r2_weighted, "rank_ic": ric, "rmse": res.rmse, "peak_memory_mb": res.peak_memory_mb},
            is_synthetic=False,
        )

    blend3_val = (val_preds["Ridge"] + val_preds["LightGBM"] + val_preds["XGBoost"]) / 3.0
    print(f"  VAL Blend3(R+L+X) | R_w^2={weighted_zero_mean_r2(y_val, blend3_val, w_val):+.5f} | RankIC={rank_ic(y_val, blend3_val):+.4f}")

    # Holdout evaluation
    p_r = ridge.predict(X_hold)
    p_l = lgbm.predict(X_hold)
    p_x = xgb.predict(X_hold)
    p_b = (p_r + p_l + p_x) / 3.0
    print(
        f"[EMPIRICAL] JS v3 Locked Holdout (date_id {hold_start}..{max_d}) | "
        f"Ridge={weighted_zero_mean_r2(y_hold, p_r, w_hold):+.5f} | "
        f"LGBM={weighted_zero_mean_r2(y_hold, p_l, w_hold):+.5f} | "
        f"XGB={weighted_zero_mean_r2(y_hold, p_x, w_hold):+.5f} | "
        f"Blend3={weighted_zero_mean_r2(y_hold, p_b, w_hold):+.5f} (RankIC={rank_ic(y_hold, p_b):+.4f})"
    )

    # Row-level Conformalized Quantile Regression (CQR + ACI) on Holdout
    q_pair = LightGBMQuantilePair(alpha=0.10, n_estimators=80, max_depth=4).fit(X_tr[-200_000:], y_tr[-200_000:])
    cal_lo, cal_hi = q_pair.predict_quantiles(X_val[-50_000:])
    cal_scores = list(cqr_conformity_scores(y_val[-50_000:], cal_lo, cal_hi))

    h_lo, h_hi = q_pair.predict_quantiles(X_hold)
    cqr_aci = ConformalizedQuantileACI(alpha=0.10, gamma=0.02)
    adj_lo, adj_hi = np.empty(len(y_hold)), np.empty(len(y_hold))

    # Update alpha_t at daily batches (respecting 1-day delayed responder_6)
    hold_days = np.sort(np.unique(d_hold))
    for d in hold_days:
        mask = d_hold == d
        q_corr = float(np.quantile(np.asarray(cal_scores[-50_000:]), min(max(1.0 - cqr_aci.alpha_t, 0.0), 1.0), method="higher"))
        adj_lo[mask] = h_lo[mask] - q_corr
        adj_hi[mask] = h_hi[mask] + q_corr
        # Daily batch update after day closes
        day_err = 1.0 - empirical_coverage(y_hold[mask], adj_lo[mask], adj_hi[mask])
        cqr_aci.alpha_t = float(np.clip(cqr_aci.alpha_t + cqr_aci.gamma * (cqr_aci.target_alpha - day_err), 0.001, 0.999))
        cal_scores.extend(cqr_conformity_scores(y_hold[mask], h_lo[mask], h_hi[mask]).tolist())

    cov_row = empirical_coverage(y_hold, adj_lo, adj_hi)
    width_row = mean_interval_width(adj_lo, adj_hi)
    rc_row = selective_risk_coverage(y_hold, p_b, adj_hi - adj_lo)
    print(f"[EMPIRICAL] JS v3 Row-Level CQR+ACI Holdout | cov={cov_row:.3f} (target=0.900) | mean_width={width_row:.4f}")
    print("[EMPIRICAL] JS v3 Row-Level Selective Risk-Coverage:", [(round(r["coverage"], 2), round(r["mse"], 4)) for r in rc_row])


if __name__ == "__main__":
    main()
