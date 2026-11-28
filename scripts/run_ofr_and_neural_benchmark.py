"""Dataset B (OFR FTSFR Fed Yield Curve) + Neural (MLP, GRU, PatchTST) empirical validation."""

from __future__ import annotations

import numpy as np
import polars as pl

from signal_lab.adaptation import AdaptationBudget
from signal_lab.evaluation import (
    SequentialEvaluator,
    empirical_coverage,
    log_experiment_run,
    mean_interval_width,
)
from signal_lab.features import add_causal_rolling_features
from signal_lab.models import EWMARidgeBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.models.neural import GRUBaseline, MLPBaseline, PatchTSTBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)


def run_ofr_yield_curve_benchmark() -> None:
    """Independent cross-market validation on OFR FTSFR Federal Reserve GSW Treasury yields."""
    df = pl.read_parquet("data/external/ofr_ftsfr/fed_yield_curve.parquet").sort("date")
    # Daily change in 10Y zero-coupon yield (percentage points)
    df = df.with_columns(
        [
            (pl.col("SVENY10") - pl.col("SVENY10").shift(1)).alias("d_y10"),
            (pl.col("SVENY10") - pl.col("SVENY02")).alias("term_spread_10_2"),
            (pl.col("SVENY02") - pl.col("SVENY02").shift(1)).alias("d_y2"),
        ]
    ).drop_nulls()

    df = add_causal_rolling_features(
        df,
        feature_cols=["d_y10", "d_y2", "term_spread_10_2"],
        windows=(5, 20, 60),
        group_col=None,
        order_cols=("date",),
    ).drop_nulls()

    feat_cols = [c for c in df.columns if "_rmean_" in c or "_rstd_" in c]
    X = df.select(feat_cols).to_numpy().astype(np.float32)
    y = df["d_y10"].to_numpy().astype(np.float64)
    dates = df["date"].cast(pl.Int32).to_numpy()
    vol = df["d_y10_rstd_20"].to_numpy().astype(np.float64)

    n = len(y)
    tr_end = int(0.50 * n)
    X_tr, y_tr = X[:tr_end], y[:tr_end]
    X_ev, y_ev, d_ev, vol_ev = X[tr_end:], y[tr_end:], dates[tr_end:], vol[tr_end:]

    ref_vol = vol[:tr_end]
    drift_scores = {
        int(d): population_stability_index(ref_vol, vol_ev[max(0, i - 60) : i + 1]) if i >= 60 else 0.0
        for i, d in enumerate(d_ev)
    }

    models = [
        ("Zero", ZeroBaseline().fit(X_tr, y_tr), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("StaticRidge", RidgeBaseline(10.0).fit(X_tr, y_tr), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("DriftEWMARidge", EWMARidgeBaseline(10.0, decay=0.995, window_size=2500).fit(X_tr, y_tr), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(20), drift_scores),
        ("MLP", MLPBaseline(hidden_dim=64, epochs=12).fit(X_tr, y_tr), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("GRU", GRUBaseline(hidden_dim=32, epochs=12).fit(X_tr, y_tr), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("PatchTST", PatchTSTBaseline(d_model=32, nhead=4, patch_size=4, epochs=12).fit(X_tr, y_tr), SequentialEvaluator(1), AdaptationBudget(0), None),
    ]

    print(f"[EMPIRICAL] Dataset B (OFR FTSFR Fed Yield Curve d_SVENY10) | train={tr_end}, eval={len(y_ev)}")
    best_pred = None
    for name, model, ev, bud, ds in models:
        res = ev.run(model, X_ev, y_ev, d_ev, budget=bud, drift_scores=ds)
        if name == "StaticRidge":
            best_pred = res.y_pred
        p95 = float(np.percentile(res.latencies_ms, 95))
        print(f"  {name:<16s} | R_w^2={res.r2_weighted:+.5f} | RMSE={res.rmse:.5f} | upd={res.updates_used:2d} | p95={p95:.3f}ms")
        log_experiment_run(
            run_id=f"ofr_yield_{name.lower()}",
            model_name=name,
            dataset_name="ofr_ftsfr_fed_yield_curve",
            metrics={
                "r2_weighted": res.r2_weighted,
                "mae": res.mae,
                "rmse": res.rmse,
                "updates_used": float(res.updates_used),
                "p95_latency_ms": p95,
                "peak_memory_mb": res.peak_memory_mb,
            },
            is_synthetic=False,
        )

    # Conformal & ACI on OFR Yield Curve
    assert best_pred is not None
    cal_len = 250
    cal_res = y_ev[:cal_len] - best_pred[:cal_len]
    q_stat = split_conformal_quantile(cal_res, alpha=0.10)
    lo_s, hi_s = best_pred[cal_len:] - q_stat, best_pred[cal_len:] + q_stat

    aci = AdaptiveConformalPredictor(0.10, 0.05)
    aci_n = AdaptiveConformalPredictor(0.10, 0.05)
    w_res = list(np.abs(cal_res))
    w_norm = list(volatility_normalized_scores(cal_res, vol_ev[:cal_len]))
    n_rem = len(y_ev) - cal_len
    lo_a, hi_a = np.empty(n_rem), np.empty(n_rem)
    lo_n, hi_n = np.empty(n_rem), np.empty(n_rem)
    for i, t in enumerate(range(cal_len, len(y_ev))):
        l1, h1 = aci.interval(best_pred[t], np.asarray(w_res[-cal_len:]))
        l2, h2 = aci_n.normalized_interval(best_pred[t], np.asarray(w_norm[-cal_len:]), vol_ev[t])
        lo_a[i], hi_a[i] = l1, h1
        lo_n[i], hi_n[i] = l2, h2
        aci.update(y_ev[t], l1, h1)
        aci_n.update(y_ev[t], l2, h2)
        err = abs(y_ev[t] - best_pred[t])
        w_res.append(err)
        w_norm.append(err / max(vol_ev[t], 1e-6))

    y_rem = y_ev[cal_len:]
    for lbl, lo, hi in [("StaticConformal", lo_s, hi_s), ("ACI", lo_a, hi_a), ("VolNormalizedACI", lo_n, hi_n)]:
        print(f"[EMPIRICAL] OFR {lbl:<18s} | cov={empirical_coverage(y_rem, lo, hi):.3f} | width={mean_interval_width(lo, hi):.4f}")


if __name__ == "__main__":
    run_ofr_yield_curve_benchmark()
