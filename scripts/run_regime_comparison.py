"""Regime-stratified evaluation (Low / Normal / High Volatility) and MoE benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.run_ind49_panel_benchmark import build_ind49_panel
from signal_lab.adaptation import AdaptationBudget
from signal_lab.evaluation import SequentialEvaluator, empirical_coverage, log_experiment_run
from signal_lab.evaluation.metrics import regime_stratified_rmse
from signal_lab.models import RidgeBaseline
from signal_lab.models.moe import RegimeMixtureOfExperts
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure


def main() -> None:
    X, y, dates, vol_proxy = build_ind49_panel(start_year=1975)
    unique_dates = np.sort(np.unique(dates))
    val_cutoff = unique_dates[int(0.85 * len(unique_dates))]
    pre_mask, hold_mask = dates < val_cutoff, dates >= val_cutoff

    X_pre, y_pre, vol_pre = X[pre_mask], y[pre_mask], vol_proxy[pre_mask]
    X_hold, y_hold, d_hold, vol_hold = X[hold_mask], y[hold_mask], dates[hold_mask], vol_proxy[hold_mask]

    # Causal tercile thresholds fit strictly on pre-holdout data
    q33, q67 = np.quantile(vol_pre, [1 / 3, 2 / 3])
    regimes_hold = np.where(vol_hold <= q33, "Low Vol", np.where(vol_hold <= q67, "Normal Vol", "High Vol"))

    hold_days = np.sort(np.unique(d_hold))
    ref_vol = vol_pre[: int(0.4 * len(vol_pre))]
    drift_scores: dict[int, float] = {}
    recent: list[float] = []
    for d in hold_days:
        recent.append(float(np.mean(vol_hold[d_hold == d])))
        drift_scores[int(d)] = (
            population_stability_index(ref_vol[::49], np.asarray(recent[-60:])) if len(recent) >= 60 else 0.0
        )

    # Note: index 3 in build_ind49_panel is excess_ret_rstd_20 (windows 5,20,60 -> rmean_5,rstd_5,rmean_20,rstd_20)
    models = {
        "StaticRidge": SequentialEvaluator(1).run(
            RidgeBaseline(5000.0).fit(X_pre[-50000:], y_pre[-50000:]), X_hold, y_hold, d_hold
        ),
        "RegimeMoE": SequentialEvaluator(1).run(
            RegimeMixtureOfExperts(5000.0, vol_col_idx=3).fit(X_pre[-50000:], y_pre[-50000:]), X_hold, y_hold, d_hold
        ),
        "StaticLightGBM": SequentialEvaluator(1).run(
            LightGBMBaseline(100, max_depth=4, num_leaves=15, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]),
            X_hold,
            y_hold,
            d_hold,
        ),
        "DriftLightGBM": SequentialEvaluator(1, drift_threshold=0.35).run(
            LightGBMBaseline(100, max_depth=4, num_leaves=15, window_size=50000).fit(X_pre[-50000:], y_pre[-50000:]),
            X_hold,
            y_hold,
            d_hold,
            budget=AdaptationBudget(10),
            drift_scores=drift_scores,
        ),
    }

    regime_order = ["Low Vol", "Normal Vol", "High Vol"]
    rmse_by_model: dict[str, list[float]] = {}
    print("[EMPIRICAL] Holdout Regime-Stratified RMSE (2018-2026):")
    for name, res in models.items():
        strat = regime_stratified_rmse(y_hold, res.y_pred, regimes_hold)
        rmse_by_model[name] = [strat[r] for r in regime_order]
        print(
            f"  {name:<15s} | Low={strat['Low Vol']:.4f} | Normal={strat['Normal Vol']:.4f} | "
            f"High={strat['High Vol']:.4f} | Worst={strat['worst_regime_rmse']:.4f}"
        )
        log_experiment_run(
            run_id=f"ind49_holdout_regime_{name.lower()}",
            model_name=name,
            dataset_name="kenneth_french_ind49_locked_holdout",
            metrics=strat,
            is_synthetic=False,
        )

    # Day-level coverage by regime
    y_pred = models["DriftLightGBM"].y_pred
    day_y = np.array([np.mean(y_hold[d_hold == d]) for d in hold_days])
    day_p = np.array([np.mean(y_pred[d_hold == d]) for d in hold_days])
    day_v = np.array([np.mean(vol_hold[d_hold == d]) for d in hold_days])
    dq33, dq67 = np.quantile(day_v[:200], [1 / 3, 2 / 3])
    day_reg = np.where(day_v[200:] <= dq33, "Low Vol", np.where(day_v[200:] <= dq67, "Normal Vol", "High Vol"))

    cal_len = 200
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
    cov_by_method = {}
    for lbl, lo, hi in [("StaticConformal", lo_s, hi_s), ("ACI", lo_a, hi_a), ("VolNormalizedACI", lo_n, hi_n)]:
        covs = [empirical_coverage(y_ev[day_reg == r], lo[day_reg == r], hi[day_reg == r]) for r in regime_order]
        cov_by_method[lbl] = covs
        print(f"  {lbl:<18s} | Low={covs[0]:.3f} | Normal={covs[1]:.3f} | High={covs[2]:.3f}")

    # Two-panel fig06_regime_comparison
    apply_qevora_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    x = np.arange(len(regime_order))
    width = 0.2
    colors = [QEVORA_PALETTE["muted"], "#8B939C", QEVORA_PALETTE["charcoal"], QEVORA_PALETTE["accent"]]
    for idx, (name, vals) in enumerate(rmse_by_model.items()):
        ax1.bar(x + (idx - 1.5) * width, vals, width, label=name, color=colors[idx])
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_order)
    ax1.set_ylabel("Out-of-Sample RMSE (%)")
    ax1.set_title("Forecast Error by Volatility Regime")
    ax1.legend(fontsize=8)

    w2 = 0.25
    c2 = [QEVORA_PALETTE["muted"], QEVORA_PALETTE["charcoal"], QEVORA_PALETTE["accent"]]
    for idx, (lbl, vals) in enumerate(cov_by_method.items()):
        ax2.bar(x + (idx - 1) * w2, vals, w2, label=lbl, color=c2[idx])
    ax2.axhline(0.90, color=QEVORA_PALETTE["charcoal"], linestyle="--", linewidth=1.2, label="Target (90%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regime_order)
    ax2.set_ylim(0.50, 1.02)
    ax2.set_ylabel("Empirical Coverage")
    ax2.set_title("Interval Reliability by Volatility Regime")
    ax2.legend(fontsize=8, loc="lower left")

    fig.suptitle("Locked Holdout (2018–2026): Regime-Stratified Accuracy & Uncertainty", fontweight="bold")
    save_publication_figure(fig, Path("artifacts/figures/publication/fig06_regime_comparison"))
    plt.close(fig)
    print("Saved fig06_regime_comparison.{svg,pdf,png}")


if __name__ == "__main__":
    main()
