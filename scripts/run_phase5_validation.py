"""Phase V: Empirical ablations, synthetic stress tests, and locked 2018-2026 holdout."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.run_ind49_panel_benchmark import build_ind49_panel
from signal_lab.adaptation import AdaptationBudget
from signal_lab.evaluation import (
    SequentialEvaluator,
    diebold_mariano_test,
    empirical_coverage,
    log_experiment_run,
    mean_interval_width,
    rank_ic,
)
from signal_lab.models import EWMARidgeBaseline, RidgeBaseline, ZeroBaseline
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure


def run_synthetic_stress_test() -> dict[str, float]:
    """[SYNTHETIC] Abrupt regime-shift + volatility-shock stress test."""
    rng = np.random.default_rng(42)
    n_days, per_day = 240, 10
    dates = np.repeat(np.arange(n_days), per_day)
    X = rng.normal(size=(n_days * per_day, 5))
    y = np.empty(n_days * per_day, dtype=float)

    # Regime 1 (days 0..119): positive beta_0; Regime 2 (days 120..239): inverted beta_0 & 3x noise
    for i, d in enumerate(dates):
        if d < 120:
            y[i] = 0.8 * X[i, 0] + 0.3 * rng.normal()
        else:
            y[i] = -0.8 * X[i, 0] + 0.9 * rng.normal()

    train_mask = dates < 80
    eval_mask = dates >= 80
    X_tr, y_tr = X[train_mask], y[train_mask]
    X_ev, y_ev, d_ev = X[eval_mask], y[eval_mask], dates[eval_mask]

    drift_scores = {
        int(d): float(np.abs(np.mean(y_ev[d_ev == d - 1] * X_ev[d_ev == d - 1, 0]) - 0.8))
        if d > 80
        else 0.0
        for d in np.unique(d_ev)
    }

    static_res = SequentialEvaluator(1).run(RidgeBaseline(1.0).fit(X_tr, y_tr), X_ev, y_ev, d_ev)
    drift_res = SequentialEvaluator(1, drift_threshold=0.5).run(
        EWMARidgeBaseline(alpha=1.0, decay=0.95, window_size=400).fit(X_tr, y_tr),
        X_ev,
        y_ev,
        d_ev,
        budget=AdaptationBudget(10),
        drift_scores=drift_scores,
    )
    print(
        f"[SYNTHETIC] Stress Test (Regime Inversion + 3x Vol) | "
        f"StaticRidge R_w^2={static_res.r2_weighted:+.4f} | "
        f"DriftEWMARidge R_w^2={drift_res.r2_weighted:+.4f} (updates={drift_res.updates_used})"
    )
    return {"static_r2": static_res.r2_weighted, "drift_r2": drift_res.r2_weighted}


def run_aci_gamma_ablation(
    day_y: np.ndarray,
    day_p: np.ndarray,
    day_v: np.ndarray,
    gammas: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.15),
    cal_len: int = 250,
) -> dict[float, tuple[float, float]]:
    """[EMPIRICAL] Ablate ACI step-size gamma on validation day-mean residuals."""
    cal_res = day_y[:cal_len] - day_p[:cal_len]
    cal_norm = volatility_normalized_scores(cal_res, day_v[:cal_len])
    y_ev = day_y[cal_len:]
    out: dict[float, tuple[float, float]] = {}

    for g in gammas:
        aci_n = AdaptiveConformalPredictor(alpha=0.10, gamma=g)
        lo_n, hi_n = np.empty(len(y_ev)), np.empty(len(y_ev))
        w_norm = list(cal_norm)
        for i, t in enumerate(range(cal_len, len(day_y))):
            l2, h2 = aci_n.normalized_interval(day_p[t], np.asarray(w_norm[-cal_len:]), day_v[t])
            lo_n[i], hi_n[i] = l2, h2
            aci_n.update(day_y[t], l2, h2)
            w_norm.append(abs(day_y[t] - day_p[t]) / max(day_v[t], 1e-6))
        out[g] = (empirical_coverage(y_ev, lo_n, hi_n), mean_interval_width(lo_n, hi_n))
    return out


def main() -> None:
    run_synthetic_stress_test()

    X, y, dates, vol_proxy = build_ind49_panel(start_year=1975)
    unique_dates = np.sort(np.unique(dates))
    n_days = len(unique_dates)
    train_cutoff = unique_dates[int(0.40 * n_days)]
    val_cutoff = unique_dates[int(0.85 * n_days)]

    pre_holdout_mask = dates < val_cutoff
    holdout_mask = dates >= val_cutoff

    X_pre, y_pre = X[pre_holdout_mask], y[pre_holdout_mask]
    X_hold, y_hold, d_hold, vol_hold = (
        X[holdout_mask],
        y[holdout_mask],
        dates[holdout_mask],
        vol_proxy[holdout_mask],
    )

    hold_days = np.sort(np.unique(d_hold))
    ref_vol = vol_proxy[dates < train_cutoff]
    drift_scores: dict[int, float] = {}
    recent_vols: list[float] = []
    for d in hold_days:
        recent_vols.append(float(np.mean(vol_hold[d_hold == d])))
        if len(recent_vols) >= 60:
            drift_scores[int(d)] = population_stability_index(ref_vol[::49], np.asarray(recent_vols[-60:]))
        else:
            drift_scores[int(d)] = 0.0

    # Single-pass Locked Final Holdout Evaluation (2018-2026: COVID-19 + 2022 rate cycle)
    max_updates = 10
    hold_interval = max(len(hold_days) // max_updates, 1)
    models = [
        ("Zero", ZeroBaseline().fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("StaticRidge", RidgeBaseline(alpha=5000.0).fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("DriftEWMARidge", EWMARidgeBaseline(alpha=5000.0, decay=0.999, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
        ("StaticLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1), AdaptationBudget(0), None),
        ("ScheduledLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1, scheduled_interval=hold_interval), AdaptationBudget(max_updates), None),
        ("DriftLightGBM", LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]), SequentialEvaluator(1, drift_threshold=0.35), AdaptationBudget(max_updates), drift_scores),
    ]

    print(f"\n[EMPIRICAL] LOCKED FINAL HOLDOUT (2018-2026) | rows={len(y_hold)}, days={len(hold_days)}")
    hold_results = {}
    for name, model, evaluator, budget, d_scores in models:
        res = evaluator.run(model, X_hold, y_hold, d_hold, budget=budget, drift_scores=d_scores)
        hold_results[name] = res
        ric = rank_ic(y_hold, res.y_pred)
        p95_lat = float(np.percentile(res.latencies_ms, 95))
        print(
            f"  {name:<18s} | R_w^2={res.r2_weighted:+.5f} | RankIC={ric:+.4f} | RMSE={res.rmse:.4f} | "
            f"upd={res.updates_used:2d} | p95={p95_lat:.2f}ms"
        )
        log_experiment_run(
            run_id=f"ind49_holdout_{name.lower()}",
            model_name=name,
            dataset_name="kenneth_french_ind49_locked_holdout",
            metrics={
                "r2_weighted": res.r2_weighted,
                "rank_ic": ric,
                "mae": res.mae,
                "rmse": res.rmse,
                "updates_used": float(res.updates_used),
                "p95_latency_ms": p95_lat,
                "peak_memory_mb": res.peak_memory_mb,
            },
            config={"max_updates": max_updates, "holdout_days": len(hold_days)},
            is_synthetic=False,
        )

    dm, p_val = diebold_mariano_test(
        (y_hold - hold_results["DriftLightGBM"].y_pred) ** 2,
        (y_hold - hold_results["StaticLightGBM"].y_pred) ** 2,
        max_lag=10,
    )
    print(f"[EMPIRICAL] Holdout DM(DriftLightGBM vs StaticLightGBM): stat={dm:.3f}, p={p_val:.4f}")

    # Holdout Uncertainty & Gamma Ablation
    y_pred = hold_results["DriftLightGBM"].y_pred
    day_y = np.array([np.mean(y_hold[d_hold == d]) for d in hold_days])
    day_p = np.array([np.mean(y_pred[d_hold == d]) for d in hold_days])
    day_v = np.array([np.mean(vol_hold[d_hold == d]) for d in hold_days])

    cal_len = 200
    q_stat = split_conformal_quantile(day_y[:cal_len] - day_p[:cal_len], alpha=0.10)
    cov_stat = empirical_coverage(day_y[cal_len:], day_p[cal_len:] - q_stat, day_p[cal_len:] + q_stat)
    print(f"[EMPIRICAL] Holdout StaticConformal | cov={cov_stat:.3f} | width={2 * q_stat:.4f}")

    ablation = run_aci_gamma_ablation(day_y, day_p, day_v, cal_len=cal_len)
    for g, (cov, w) in ablation.items():
        print(f"[EMPIRICAL] Holdout VolNormalizedACI (gamma={g:.2f}) | cov={cov:.3f} | width={w:.4f}")

    # Plot gamma ablation trade-off (Coverage vs Width)
    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    gammas = list(ablation.keys())
    covs = [ablation[g][0] for g in gammas]
    widths = [ablation[g][1] for g in gammas]
    ax.plot(gammas, covs, marker="o", color=QEVORA_PALETTE["accent"], linewidth=2.2, label="Empirical Coverage")
    ax.axhline(0.90, color=QEVORA_PALETTE["charcoal"], linestyle="--", linewidth=1.2, label="Target (90%)")
    ax.set_xlabel(r"ACI Step Size ($\gamma$)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Locked Holdout (2018-2026): ACI Step-Size Sensitivity")
    ax.set_ylim(0.80, 0.96)
    ax2 = ax.twinx()
    ax2.plot(gammas, widths, marker="s", linestyle=":", color=QEVORA_PALETTE["charcoal"], linewidth=1.8, label="Mean Width")
    ax2.set_ylabel("Mean Interval Width (%)")
    ax.legend(loc="lower left")
    save_publication_figure(fig, Path("artifacts/figures/evaluation/ind49_holdout_gamma_ablation"))
    plt.close(fig)
    print("Saved ablation figure -> artifacts/figures/evaluation/ind49_holdout_gamma_ablation.{svg,pdf,png}")


if __name__ == "__main__":
    main()
