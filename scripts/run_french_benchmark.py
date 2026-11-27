"""Run empirical Phase I-IV benchmark on Kenneth R. French daily factor returns."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from signal_lab.adaptation import AdaptationBudget
from signal_lab.decision import selective_risk_coverage
from signal_lab.evaluation import (
    SequentialEvaluator,
    block_bootstrap_ci,
    diebold_mariano_test,
    empirical_coverage,
    log_experiment_run,
    mean_interval_width,
)
from signal_lab.features import add_causal_rolling_features
from signal_lab.models import EWMARidgeBaseline, OnlineSGDBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure


def load_causal_french_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load FF5 + Momentum, build strictly causal features, and return arrays."""
    ff5 = pl.read_parquet("data/external/kenneth_french/ff5_daily.parquet")
    mom = pl.read_parquet("data/external/kenneth_french/mom_daily.parquet")
    df = ff5.join(mom, on="date", how="inner").sort("date")

    factor_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    df_feat = add_causal_rolling_features(
        df,
        feature_cols=factor_cols,
        windows=(5, 20, 60),
        group_col=None,
        order_cols=("date",),
    ).drop_nulls()

    feat_cols = [c for c in df_feat.columns if "_rmean_" in c or "_rstd_" in c]
    X = df_feat.select(feat_cols).to_numpy()
    y = df_feat["Mkt-RF"].to_numpy()
    dates_int = df_feat["date"].cast(pl.Int32).to_numpy()
    vol_proxy = df_feat["Mkt-RF_rstd_20"].to_numpy()
    return X, y, dates_int, vol_proxy, feat_cols


def main() -> None:
    X, y, dates, vol_proxy, feat_cols = load_causal_french_dataset()
    n = len(y)
    train_end = int(0.45 * n)  # ~1963-1991
    val_end = int(0.85 * n)    # ~1991-2017 (last 15% locked for Phase V)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val, d_val, vol_val = X[train_end:val_end], y[train_end:val_end], dates[train_end:val_end], vol_proxy[train_end:val_end]

    # Compute causal rolling PSI drift scores on Mkt-RF 20-day volatility
    ref_vol = vol_proxy[:train_end]
    drift_scores: dict[int, float] = {}
    for idx, d in enumerate(d_val):
        if idx >= 60:
            drift_scores[int(d)] = population_stability_index(ref_vol, vol_val[idx - 60 : idx])
        else:
            drift_scores[int(d)] = 0.0

    max_updates = 25
    models_and_configs = [
        ("Zero", ZeroBaseline().fit(X_train, y_train), SequentialEvaluator(label_delay_steps=1), AdaptationBudget(0), None),
        ("StaticRidge", RidgeBaseline(alpha=10.0).fit(X_train, y_train), SequentialEvaluator(label_delay_steps=1), AdaptationBudget(0), None),
        ("ScheduledEWMARidge", EWMARidgeBaseline(alpha=10.0, decay=0.995, window_size=2500).fit(X_train, y_train), SequentialEvaluator(label_delay_steps=1, scheduled_interval=250), AdaptationBudget(max_updates), None),
        ("DriftEWMARidge", EWMARidgeBaseline(alpha=10.0, decay=0.995, window_size=2500).fit(X_train, y_train), SequentialEvaluator(label_delay_steps=1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
        ("OnlineSGD", OnlineSGDBaseline(alpha=1e-3, eta0=1e-3).fit(X_train, y_train), SequentialEvaluator(label_delay_steps=1, scheduled_interval=250), AdaptationBudget(max_updates), None),
    ]

    results = {}
    print(f"[EMPIRICAL] Kenneth French Daily Mkt-RF | train={len(y_train)}, val={len(y_val)}, locked_holdout={n - val_end}, n_features={len(feat_cols)}")
    for name, model, evaluator, budget, d_scores in models_and_configs:
        res = evaluator.run(model, X_val, y_val, d_val, budget=budget, drift_scores=d_scores)
        results[name] = res
        p95_lat = float(np.percentile(res.latencies_ms, 95))
        print(
            f"  {name:<20s} | R_w^2={res.r2_weighted:+.5f} | MAE={res.mae:.4f} | RMSE={res.rmse:.4f} | "
            f"updates={res.updates_used:2d} | p95_lat={p95_lat:.3f}ms | peak_mem={res.peak_memory_mb:.1f}MB"
        )
        log_experiment_run(
            run_id=f"french_{name.lower()}",
            model_name=name,
            dataset_name="kenneth_french_ff5_mom",
            metrics={
                "r2_weighted": res.r2_weighted,
                "mae": res.mae,
                "rmse": res.rmse,
                "updates_used": float(res.updates_used),
                "p95_latency_ms": p95_lat,
                "peak_memory_mb": res.peak_memory_mb,
            },
            config={"train_end": train_end, "val_end": val_end, "max_updates": max_updates},
            is_synthetic=False,
        )

    # Diebold-Mariano & Block Bootstrap comparing DriftEWMARidge vs StaticRidge
    loss_static = (y_val - results["StaticRidge"].y_pred) ** 2
    loss_drift = (y_val - results["DriftEWMARidge"].y_pred) ** 2
    dm_stat, p_val = diebold_mariano_test(loss_drift, loss_static, max_lag=5)
    diff_mean, ci_lo, ci_hi = block_bootstrap_ci(loss_drift - loss_static, block_size=20, n_bootstrap=1000)
    print(f"[EMPIRICAL] DM(DriftEWMARidge vs StaticRidge): stat={dm_stat:.3f}, p={p_val:.4f}, mean_loss_diff={diff_mean:.5f} [{ci_lo:.5f}, {ci_hi:.5f}]")

    # Uncertainty Calibration: Static Conformal vs ACI vs Volatility-Normalized ACI
    y_pred = results["DriftEWMARidge"].y_pred
    calib_len = 250
    eval_start = calib_len
    cal_res = y_val[:calib_len] - y_pred[:calib_len]
    cal_norm = volatility_normalized_scores(cal_res, vol_val[:calib_len])

    q_static = split_conformal_quantile(cal_res, alpha=0.10)
    lo_static = y_pred[eval_start:] - q_static
    hi_static = y_pred[eval_start:] + q_static

    aci = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    aci_norm = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    lo_aci, hi_aci = np.empty(len(y_val) - eval_start), np.empty(len(y_val) - eval_start)
    lo_naci, hi_naci = np.empty(len(y_val) - eval_start), np.empty(len(y_val) - eval_start)

    res_window = list(np.abs(cal_res))
    norm_window = list(cal_norm)
    for i, t in enumerate(range(eval_start, len(y_val))):
        l1, h1 = aci.interval(y_pred[t], np.asarray(res_window[-calib_len:]))
        l2, h2 = aci_norm.normalized_interval(y_pred[t], np.asarray(norm_window[-calib_len:]), vol_val[t])
        lo_aci[i], hi_aci[i] = l1, h1
        lo_naci[i], hi_naci[i] = l2, h2
        aci.update(y_val[t], l1, h1)
        aci_norm.update(y_val[t], l2, h2)
        err = abs(y_val[t] - y_pred[t])
        res_window.append(err)
        norm_window.append(err / max(vol_val[t], 1e-6))

    y_eval = y_val[eval_start:]
    for label, lo, hi in [
        ("StaticConformal", lo_static, hi_static),
        ("ACI", lo_aci, hi_aci),
        ("VolNormalizedACI", lo_naci, hi_naci),
    ]:
        cov = empirical_coverage(y_eval, lo, hi)
        width = mean_interval_width(lo, hi)
        print(f"[EMPIRICAL] {label:<18s} | coverage={cov:.3f} (target=0.900) | mean_width={width:.4f}")

    # Selective prediction (Risk-Coverage) using Volatility-Normalized ACI interval width
    rc = selective_risk_coverage(y_eval, y_pred[eval_start:], hi_naci - lo_naci)
    print("[EMPIRICAL] Selective Prediction (VolNormalizedACI):", [(round(r["coverage"], 2), round(r["mse"], 4)) for r in rc])

    # Generate Qevora-styled publication figure for Risk-Coverage
    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    covs = [r["coverage"] for r in rc]
    mses = [r["mse"] for r in rc]
    ax.plot(covs, mses, marker="o", color=QEVORA_PALETTE["accent"], linewidth=2.2, label="VolNormalizedACI Abstention")
    ax.set_xlabel("Prediction Coverage (Fraction Retained)")
    ax.set_ylabel("Mean Squared Error (Mkt-RF, %²)")
    ax.set_title("Empirical Risk-Coverage Curve (Kenneth French Daily, 1991-2017)")
    ax.invert_xaxis()
    ax.legend()
    save_publication_figure(fig, Path("artifacts/figures/evaluation/french_risk_coverage"))
    plt.close(fig)
    print("Saved publication figure -> artifacts/figures/evaluation/french_risk_coverage.{svg,pdf,png}")


if __name__ == "__main__":
    main()
