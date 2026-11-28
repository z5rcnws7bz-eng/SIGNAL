"""Dataset A (Jane Street Real-Time Market Data Forecasting) empirical benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from signal_lab.adaptation import AdaptationBudget
from signal_lab.decision import selective_risk_coverage
from signal_lab.evaluation import (
    SequentialEvaluator,
    diebold_mariano_test,
    empirical_coverage,
    log_experiment_run,
    mean_interval_width,
    rank_ic,
)
from signal_lab.models import EWMARidgeBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.models.neural import MLPBaseline
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure


def load_jane_street_partition(
    path: str = "data/raw/jane_street/train.parquet/partition_id=0/part-0.parquet",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Memory-efficient Polars scan of Jane Street partition_id=0."""
    lf = pl.scan_parquet(path)
    feat_cols = [f"feature_{i:02d}" for i in range(79)]
    df = (
        lf.select(["date_id", "time_id", "symbol_id", "weight", "responder_6", *feat_cols])
        .with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in feat_cols])
        .sort(["date_id", "time_id", "symbol_id"])
        .collect()
    )
    X = df.select(feat_cols).to_numpy()
    y = df["responder_6"].to_numpy().astype(np.float64)
    w = df["weight"].to_numpy().astype(np.float64)
    dates = df["date_id"].to_numpy().astype(np.int64)
    time_ids = df["time_id"].to_numpy().astype(np.int64)
    return X, y, w, dates, time_ids


def main() -> None:
    X, y, w, dates, _ = load_jane_street_partition()
    train_mask = dates < 100
    val_mask = (dates >= 100) & (dates < 145)
    hold_mask = dates >= 145

    X_tr, y_tr, w_tr = X[train_mask], y[train_mask], w[train_mask]
    X_val, y_val, w_val, d_val = X[val_mask], y[val_mask], w[val_mask], dates[val_mask]
    X_hold, y_hold, w_hold, d_hold = X[hold_mask], y[hold_mask], w[hold_mask], dates[hold_mask]

    # Causal PSI drift on feature_06 cross-sectional dispersion (proxy for market state)
    ref_disp = np.array([float(np.std(X_tr[dates[train_mask] == d, 6])) for d in np.unique(dates[train_mask])])
    val_days = np.sort(np.unique(d_val))
    drift_scores: dict[int, float] = {}
    recent_disp: list[float] = []
    for d in val_days:
        recent_disp.append(float(np.std(X_val[d_val == d, 6])))
        drift_scores[int(d)] = (
            population_stability_index(ref_disp, np.asarray(recent_disp[-15:])) if len(recent_disp) >= 15 else 0.0
        )

    max_updates = 8
    sched_int = max(len(val_days) // max_updates, 1)
    # Subsample last 250k train rows for tree/neural fit within 16 GB RAM budget
    tr_slice = slice(-250_000, None)

    configs = [
        ("Zero", ZeroBaseline().fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("StaticRidge", RidgeBaseline(1000.0).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("DriftEWMARidge", EWMARidgeBaseline(1000.0, decay=0.9999, window_size=150_000).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
        ("StaticLightGBM", LightGBMBaseline(n_estimators=100, max_depth=5, num_leaves=31, window_size=150_000).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("ScheduledLightGBM", LightGBMBaseline(n_estimators=100, max_depth=5, num_leaves=31, window_size=150_000).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1, scheduled_interval=sched_int), AdaptationBudget(max_updates), None),
        ("DriftLightGBM", LightGBMBaseline(n_estimators=100, max_depth=5, num_leaves=31, window_size=150_000).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
        ("MLP", MLPBaseline(hidden_dim=64, epochs=6).fit(X_tr[tr_slice], y_tr[tr_slice], w_tr[tr_slice]), SequentialEvaluator(1), AdaptationBudget(0), None),
    ]

    print(f"[EMPIRICAL] Dataset A (Jane Street partition_0) | train={len(y_tr)}, val={len(y_val)}, holdout={len(y_hold)}")
    val_results = {}
    for name, model, ev, bud, ds in configs:
        res = ev.run(model, X_val, y_val, d_val, weights=w_val, budget=bud, drift_scores=ds)
        val_results[name] = res
        ric = rank_ic(y_val, res.y_pred)
        p95 = float(np.percentile(res.latencies_ms, 95))
        print(
            f"  VAL {name:<18s} | R_w^2={res.r2_weighted:+.5f} | RankIC={ric:+.4f} | RMSE={res.rmse:.4f} | "
            f"upd={res.updates_used:2d} | p95={p95:.2f}ms | mem={res.peak_memory_mb:.1f}MB"
        )
        log_experiment_run(
            run_id=f"js_val_{name.lower()}",
            model_name=name,
            dataset_name="jane_street_partition_0_val",
            metrics={
                "r2_weighted": res.r2_weighted,
                "rank_ic": ric,
                "mae": res.mae,
                "rmse": res.rmse,
                "updates_used": float(res.updates_used),
                "p95_latency_ms": p95,
                "peak_memory_mb": res.peak_memory_mb,
            },
            config={"date_range": "100..144", "max_updates": max_updates},
            is_synthetic=False,
        )

    dm, p_val = diebold_mariano_test(
        w_val * (y_val - val_results["DriftLightGBM"].y_pred) ** 2,
        w_val * (y_val - val_results["StaticLightGBM"].y_pred) ** 2,
        max_lag=5,
    )
    print(f"[EMPIRICAL] JS Val DM(DriftLightGBM vs StaticLightGBM): stat={dm:.3f}, p={p_val:.4f}")

    # Locked Holdout (date_id 145..169) on top baselines
    hold_lgb = LightGBMBaseline(n_estimators=100, max_depth=5, num_leaves=31, window_size=150_000).fit(
        X[dates < 145][-200_000:], y[dates < 145][-200_000:], w[dates < 145][-200_000:]
    )
    hold_res = SequentialEvaluator(1).run(hold_lgb, X_hold, y_hold, d_hold, weights=w_hold)
    print(f"[EMPIRICAL] JS Locked Holdout (date_id 145..169) StaticLightGBM | R_w^2={hold_res.r2_weighted:+.5f} | RankIC={rank_ic(y_hold, hold_res.y_pred):+.4f}")

    # Day-level uncertainty calibration & selective prediction on Val DriftLightGBM
    y_pred = val_results["DriftLightGBM"].y_pred
    day_y = np.array([np.average(y_val[d_val == d], weights=w_val[d_val == d]) for d in val_days])
    day_p = np.array([np.average(y_pred[d_val == d], weights=w_val[d_val == d]) for d in val_days])
    day_v = np.array([float(np.std(y_val[d_val == d])) for d in val_days])

    cal_len = 15
    cal_res = day_y[:cal_len] - day_p[:cal_len]
    q_stat = split_conformal_quantile(cal_res, alpha=0.10)
    lo_s, hi_s = day_p[cal_len:] - q_stat, day_p[cal_len:] + q_stat

    aci = AdaptiveConformalPredictor(0.10, 0.05)
    aci_n = AdaptiveConformalPredictor(0.10, 0.05)
    w_res = list(np.abs(cal_res))
    w_norm = list(volatility_normalized_scores(cal_res, day_v[:cal_len]))
    n_ev = len(day_y) - cal_len
    lo_a, hi_a = np.empty(n_ev), np.empty(n_ev)
    lo_n, hi_n = np.empty(n_ev), np.empty(n_ev)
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
        print(f"[EMPIRICAL] JS {lbl:<18s} | cov={empirical_coverage(y_ev, lo, hi):.3f} | width={mean_interval_width(lo, hi):.4f}")

    # Row-level selective prediction using absolute predicted magnitude / confidence proxy or interval width
    rc = selective_risk_coverage(y_ev, day_p[cal_len:], hi_n - lo_n)
    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    names = list(val_results.keys())
    r2s = [val_results[k].r2_weighted for k in names]
    colors = [QEVORA_PALETTE["accent"] if "Drift" in k else QEVORA_PALETTE["charcoal"] for k in names]
    ax.barh(names, r2s, color=colors)
    ax.axvline(0.0, color=QEVORA_PALETTE["charcoal"], linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"Weighted Zero-Mean $R_w^2$ (Jane Street Official Metric)")
    ax.set_title("Dataset A (Jane Street Partition 0, date_id 100–144): Model Comparison")
    save_publication_figure(fig, Path("artifacts/figures/publication/fig07_jane_street_benchmark"))
    plt.close(fig)
    print("JS Selective Risk-Coverage:", [(round(r["coverage"], 2), round(r["mse"], 5)) for r in rc])
    print("Saved fig07_jane_street_benchmark.{svg,pdf,png}")


if __name__ == "__main__":
    main()
