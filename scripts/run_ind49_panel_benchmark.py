"""Empirical Phase II-IV cross-sectional panel benchmark on 49 Industry Portfolios."""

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
    rank_ic,
)
from signal_lab.features import add_causal_rolling_features
from signal_lab.models import EWMARidgeBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure


def build_ind49_panel(start_year: int = 1975) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct strictly causal (date, industry) panel from 1975-2026."""
    ind = pl.read_parquet("data/external/kenneth_french/ind49_daily.parquet")
    ff5 = pl.read_parquet("data/external/kenneth_french/ff5_daily.parquet")
    mom = pl.read_parquet("data/external/kenneth_french/mom_daily.parquet")

    industries = [c for c in ind.columns if c != "date"]
    panel = (
        ind.filter(pl.col("date").dt.year() >= start_year)
        .unpivot(index="date", on=industries, variable_name="symbol_id", value_name="ret")
        .drop_nulls("ret")
        .join(ff5.select(["date", "Mkt-RF", "SMB", "HML", "RF"]), on="date", how="inner")
        .join(mom, on="date", how="inner")
        .with_columns((pl.col("ret") - pl.col("RF")).alias("excess_ret"))
        .sort(["symbol_id", "date"])
    )

    panel = add_causal_rolling_features(
        panel,
        feature_cols=["excess_ret", "Mkt-RF", "SMB", "HML", "Mom"],
        windows=(5, 20, 60),
        group_col="symbol_id",
        order_cols=("date",),
    ).drop_nulls()

    panel = panel.sort(["date", "symbol_id"])
    feat_cols = [c for c in panel.columns if "_rmean_" in c or "_rstd_" in c]
    X = panel.select(feat_cols).to_numpy().astype(np.float32)
    y = panel["excess_ret"].to_numpy().astype(np.float64)
    dates = panel["date"].cast(pl.Int32).to_numpy()
    vol_proxy = panel["excess_ret_rstd_20"].to_numpy().astype(np.float64)
    return X, y, dates, vol_proxy


def main() -> None:
    X, y, dates, vol_proxy = build_ind49_panel(start_year=1975)
    unique_dates = np.sort(np.unique(dates))
    n_days = len(unique_dates)
    train_cutoff = unique_dates[int(0.40 * n_days)]  # ~1975-1995
    val_cutoff = unique_dates[int(0.85 * n_days)]    # ~1995-2018 (last 15% locked)

    train_mask = dates < train_cutoff
    val_mask = (dates >= train_cutoff) & (dates < val_cutoff)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val, d_val, vol_val = X[val_mask], y[val_mask], dates[val_mask], vol_proxy[val_mask]

    # Causal PSI drift computed on daily cross-sectional mean volatility
    ref_vol = vol_proxy[train_mask]
    val_days = np.sort(np.unique(d_val))
    drift_scores: dict[int, float] = {}
    recent_vols: list[float] = []
    for d in val_days:
        day_vol = float(np.mean(vol_val[d_val == d]))
        recent_vols.append(day_vol)
        if len(recent_vols) >= 60:
            drift_scores[int(d)] = population_stability_index(ref_vol[::49], np.asarray(recent_vols[-60:]))
        else:
            drift_scores[int(d)] = 0.0

    max_updates = 20
    val_interval = max(len(val_days) // max_updates, 1)

    configs = [
        ("Zero", ZeroBaseline().fit(X_train, y_train), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("StaticRidge", RidgeBaseline(alpha=5000.0).fit(X_train, y_train), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("ScheduledEWMARidge", EWMARidgeBaseline(alpha=5000.0, decay=0.999, window_size=50000).fit(X_train, y_train), SequentialEvaluator(1, scheduled_interval=val_interval), AdaptationBudget(max_updates), None),
        ("DriftEWMARidge", EWMARidgeBaseline(alpha=5000.0, decay=0.999, window_size=50000).fit(X_train, y_train), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
        ("StaticLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_train, y_train), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("ScheduledLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_train, y_train), SequentialEvaluator(1, scheduled_interval=val_interval), AdaptationBudget(max_updates), None),
        ("DriftLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_train, y_train), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
    ]

    results = {}
    print(f"[EMPIRICAL] 49-Industry Panel | train={len(y_train)} rows, val={len(y_val)} rows, locked={int(np.sum(dates >= val_cutoff))} rows")
    for name, model, evaluator, budget, d_scores in configs:
        res = evaluator.run(model, X_val, y_val, d_val, budget=budget, drift_scores=d_scores)
        results[name] = res
        ric = rank_ic(y_val, res.y_pred)
        p95_lat = float(np.percentile(res.latencies_ms, 95))
        print(
            f"  {name:<20s} | R_w^2={res.r2_weighted:+.5f} | RankIC={ric:+.4f} | RMSE={res.rmse:.4f} | "
            f"upd={res.updates_used:2d} | p95={p95_lat:.2f}ms | mem={res.peak_memory_mb:.1f}MB"
        )
        log_experiment_run(
            run_id=f"ind49_{name.lower()}",
            model_name=name,
            dataset_name="kenneth_french_ind49_panel",
            metrics={
                "r2_weighted": res.r2_weighted,
                "rank_ic": ric,
                "mae": res.mae,
                "rmse": res.rmse,
                "updates_used": float(res.updates_used),
                "p95_latency_ms": p95_lat,
                "peak_memory_mb": res.peak_memory_mb,
            },
            config={"max_updates": max_updates, "val_days": len(val_days)},
            is_synthetic=False,
        )

    # Diebold-Mariano: DriftLightGBM vs StaticLightGBM
    l_drift = (y_val - results["DriftLightGBM"].y_pred) ** 2
    l_static = (y_val - results["StaticLightGBM"].y_pred) ** 2
    dm, p_val = diebold_mariano_test(l_drift, l_static, max_lag=10)
    diff_mean, ci_lo, ci_hi = block_bootstrap_ci(l_drift - l_static, block_size=100, n_bootstrap=500)
    print(f"[EMPIRICAL] DM(DriftLightGBM vs StaticLightGBM): stat={dm:.3f}, p={p_val:.4f}, diff={diff_mean:.5f} [{ci_lo:.5f}, {ci_hi:.5f}]")

    # Day-level uncertainty calibration on cross-sectional mean error of DriftLightGBM
    y_pred = results["DriftLightGBM"].y_pred
    day_y = np.array([np.mean(y_val[d_val == d]) for d in val_days])
    day_p = np.array([np.mean(y_pred[d_val == d]) for d in val_days])
    day_v = np.array([np.mean(vol_val[d_val == d]) for d in val_days])

    cal_len = 250
    cal_res = day_y[:cal_len] - day_p[:cal_len]
    cal_norm = volatility_normalized_scores(cal_res, day_v[:cal_len])

    q_stat = split_conformal_quantile(cal_res, alpha=0.10)
    lo_s, hi_s = day_p[cal_len:] - q_stat, day_p[cal_len:] + q_stat

    aci = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    aci_n = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    n_eval = len(day_y) - cal_len
    lo_a, hi_a = np.empty(n_eval), np.empty(n_eval)
    lo_n, hi_n = np.empty(n_eval), np.empty(n_eval)
    w_res, w_norm = list(np.abs(cal_res)), list(cal_norm)

    for i, t in enumerate(range(cal_len, len(day_y))):
        l1, h1 = aci.interval(day_p[t], np.asarray(w_res[-cal_len:]))
        l2, h2 = aci_n.normalized_interval(day_p[t], np.asarray(w_norm[-cal_len:]), day_v[t])
        lo_a[i], hi_a[i] = l1, h1
        lo_n[i], hi_n[i] = l2, h2
        aci.update(day_y[t], l1, h1)
        aci_n.update(day_y[t], l2, h2)
        err = abs(day_y[t] - day_p[t])
        w_res.append(err)
        w_norm.append(err / max(day_v[t], 1e-6))

    y_ev = day_y[cal_len:]
    for lbl, lo, hi in [("StaticConformal", lo_s, hi_s), ("ACI", lo_a, hi_a), ("VolNormalizedACI", lo_n, hi_n)]:
        print(f"[EMPIRICAL] Panel Day-Mean {lbl:<18s} | cov={empirical_coverage(y_ev, lo, hi):.3f} | width={mean_interval_width(lo, hi):.4f}")

    # Plot 1: Rolling 250-day Empirical Coverage across regimes
    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    window = 250
    cov_s = np.convolve(((y_ev >= lo_s) & (y_ev <= hi_s)).astype(float), np.ones(window) / window, mode="valid")
    cov_a = np.convolve(((y_ev >= lo_a) & (y_ev <= hi_a)).astype(float), np.ones(window) / window, mode="valid")
    cov_n = np.convolve(((y_ev >= lo_n) & (y_ev <= hi_n)).astype(float), np.ones(window) / window, mode="valid")
    ax.plot(cov_s, linestyle=":", color=QEVORA_PALETTE["muted"], linewidth=1.8, label="Static Conformal")
    ax.plot(cov_a, linestyle="--", color=QEVORA_PALETTE["charcoal"], linewidth=1.8, label="ACI")
    ax.plot(cov_n, linestyle="-", color=QEVORA_PALETTE["accent"], linewidth=2.2, label="Vol-Normalized ACI")
    ax.axhline(0.90, color=QEVORA_PALETTE["charcoal"], linestyle="-.", linewidth=1.0, alpha=0.7, label="Target (90%)")
    ax.set_xlabel("Evaluation Trading Days (250-day Rolling Window)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Rolling 250-Day Coverage Under Distribution Shift (49-Industry Panel)")
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="lower right")
    save_publication_figure(fig, Path("artifacts/figures/evaluation/ind49_regime_coverage"))
    plt.close(fig)

    # Plot 2: Selective Risk-Coverage
    rc = selective_risk_coverage(y_ev, day_p[cal_len:], hi_n - lo_n)
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.0))
    ax2.plot([r["coverage"] for r in rc], [r["mse"] for r in rc], marker="o", color=QEVORA_PALETTE["accent"], linewidth=2.2)
    ax2.set_xlabel("Prediction Coverage (Fraction Retained)")
    ax2.set_ylabel("Mean Squared Error (%²)")
    ax2.set_title("Selective Prediction Risk-Coverage (49-Industry Panel)")
    ax2.invert_xaxis()
    save_publication_figure(fig2, Path("artifacts/figures/evaluation/ind49_risk_coverage"))
    plt.close(fig2)
    print("Saved figures -> artifacts/figures/evaluation/ind49_{regime_coverage,risk_coverage}.{svg,pdf,png}")


if __name__ == "__main__":
    main()
