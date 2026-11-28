"""Generate publication-grade quantitative finance figures from SIGNAL empirical data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm

from signal_lab.adaptation import AdaptationBudget
from signal_lab.evaluation import SequentialEvaluator
from signal_lab.features import add_causal_rolling_features
from signal_lab.models.tree import LightGBMBaseline
from signal_lab.regimes import population_stability_index
from signal_lab.uncertainty import (
    AdaptiveConformalPredictor,
    split_conformal_quantile,
    volatility_normalized_scores,
)
from signal_lab.visualization import QEVORA_PALETTE, apply_qevora_style, save_publication_figure

PUB_DIR = Path("artifacts/figures/publication")


def fig01_feature_correlation_matrix() -> None:
    """Correlation heatmap of FF5 + Momentum factors and causal volatility proxies."""
    ff5 = pl.read_parquet("data/external/kenneth_french/ff5_daily.parquet")
    mom = pl.read_parquet("data/external/kenneth_french/mom_daily.parquet")
    df = ff5.join(mom, on="date", how="inner").sort("date")
    df = add_causal_rolling_features(
        df, feature_cols=["Mkt-RF", "SMB", "HML", "Mom"], windows=(20,), group_col=None, order_cols=("date",)
    ).drop_nulls()

    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "Mkt-RF_rstd_20", "HML_rstd_20", "Mom_rstd_20"]
    labels = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "Vol(Mkt)", "Vol(HML)", "Vol(Mom)"]
    corr = np.corrcoef(df.select(cols).to_numpy(), rowvar=False)

    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            txt_color = "white" if abs(val) > 0.55 else QEVORA_PALETTE["charcoal"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")
    ax.set_title("Empirical Factor & Causal Volatility Correlation (1963–2026)")
    save_publication_figure(fig, PUB_DIR / "fig01_feature_correlation_matrix")
    plt.close(fig)


def fig02_response_distribution_tails() -> None:
    """Log-density tail comparison of daily Mkt-RF returns vs. fitted Gaussian."""
    ff5 = pl.read_parquet("data/external/kenneth_french/ff5_daily.parquet")
    y = ff5["Mkt-RF"].to_numpy()
    mu, sd = float(np.mean(y)), float(np.std(y))
    ek = float(kurtosis(y))

    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bins = np.linspace(-12.0, 12.0, 120)
    ax.hist(y, bins=bins, density=True, color=QEVORA_PALETTE["charcoal"], alpha=0.65, label="Empirical Mkt-RF")
    xs = np.linspace(-12.0, 12.0, 400)
    ax.plot(xs, norm.pdf(xs, mu, sd), color=QEVORA_PALETTE["accent"], linewidth=2.2, linestyle="--", label="Gaussian Fit")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlabel("Daily Excess Return (%)")
    ax.set_ylabel("Probability Density (Log Scale)")
    ax.set_title(f"Heavy-Tailed Return Distribution (Excess Kurtosis = {ek:.1f}, 1963–2026)")
    ax.legend()
    save_publication_figure(fig, PUB_DIR / "fig02_response_distribution_tails")
    plt.close(fig)


def fig03_regime_volatility_psi() -> None:
    """Realized 20-day volatility and causal PSI drift across 1995–2026 market crises."""
    ind = pl.read_parquet("data/external/kenneth_french/ind49_daily.parquet")
    industries = [c for c in ind.columns if c != "date"]
    df = (
        ind.filter(pl.col("date").dt.year() >= 1975)
        .with_columns(pl.mean_horizontal(industries).alias("ew_ret"))
        .select(["date", "ew_ret"])
        .sort("date")
        .with_columns(pl.col("ew_ret").shift(1).rolling_std(20).alias("vol20"))
        .drop_nulls()
    )
    dates = df["date"].to_numpy()
    vol = df["vol20"].to_numpy()
    split_idx = int(0.40 * len(vol))
    ref_vol = vol[:split_idx]

    eval_dates = dates[split_idx:]
    eval_vol = vol[split_idx:]
    psi_vals = np.array([
        population_stability_index(ref_vol, eval_vol[max(0, i - 60) : i + 1]) if i >= 60 else 0.0
        for i in range(len(eval_vol))
    ])

    apply_qevora_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True)
    ax1.plot(eval_dates, eval_vol, color=QEVORA_PALETTE["charcoal"], linewidth=1.0)
    ax1.set_ylabel("20d Realized Vol (%)")
    ax1.set_title("Cross-Sectional Volatility & Causal PSI Drift Detection (1995–2026)")

    ax2.plot(eval_dates, psi_vals, color=QEVORA_PALETTE["accent"], linewidth=1.2, label="Causal PSI (60d window)")
    ax2.axhline(0.35, color=QEVORA_PALETTE["charcoal"], linestyle="--", linewidth=1.2, label="Retrain Threshold (PSI = 0.35)")
    ax2.set_ylabel("PSI Drift Score")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")

    for yr_str, label in [("2008-10-15", "2008 GFC"), ("2020-03-16", "2020 COVID"), ("2022-06-15", "2022 Rates")]:
        dt = np.datetime64(yr_str)
        ax1.axvline(dt, color=QEVORA_PALETTE["accent"], linestyle=":", alpha=0.7)
        ax2.axvline(dt, color=QEVORA_PALETTE["accent"], linestyle=":", alpha=0.7)
        ax1.text(dt, float(np.max(eval_vol)) * 0.88, f" {label}", fontsize=8, color=QEVORA_PALETTE["charcoal"])

    save_publication_figure(fig, PUB_DIR / "fig03_regime_volatility_psi")
    plt.close(fig)


def fig04_adaptive_prediction_intervals() -> None:
    """Zoomed 2020 COVID-19 shock: Static Conformal vs. Vol-Normalized ACI bands."""
    from scripts.run_ind49_panel_benchmark import build_ind49_panel

    X, y, dates, vol_proxy = build_ind49_panel(start_year=1975)
    unique_dates = np.sort(np.unique(dates))
    val_cutoff = unique_dates[int(0.85 * len(unique_dates))]
    pre_mask, hold_mask = dates < val_cutoff, dates >= val_cutoff

    model = LightGBMBaseline(n_estimators=100, max_depth=4, num_leaves=15, window_size=50000).fit(
        X[pre_mask][-50000:], y[pre_mask][-50000:]
    )
    res = SequentialEvaluator(1).run(model, X[hold_mask], y[hold_mask], dates[hold_mask], budget=AdaptationBudget(0))
    hold_days = np.sort(np.unique(dates[hold_mask]))
    day_y = np.array([np.mean(y[hold_mask][dates[hold_mask] == d]) for d in hold_days])
    day_p = np.array([np.mean(res.y_pred[dates[hold_mask] == d]) for d in hold_days])
    day_v = np.array([np.mean(vol_proxy[hold_mask][dates[hold_mask] == d]) for d in hold_days])

    cal_len = 200
    q_stat = split_conformal_quantile(day_y[:cal_len] - day_p[:cal_len], alpha=0.10)
    aci_n = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)
    w_norm = list(volatility_normalized_scores(day_y[:cal_len] - day_p[:cal_len], day_v[:cal_len]))
    lo_n, hi_n = np.empty(len(day_y) - cal_len), np.empty(len(day_y) - cal_len)
    for i, t in enumerate(range(cal_len, len(day_y))):
        lo, hi = aci_n.normalized_interval(day_p[t], np.asarray(w_norm[-cal_len:]), day_v[t])
        lo_n[i], hi_n[i] = lo, hi
        aci_n.update(day_y[t], lo, hi)
        w_norm.append(abs(day_y[t] - day_p[t]) / max(day_v[t], 1e-6))

    # Zoom into 2020 shock window (days ~250..450 of holdout evaluation)
    sl = slice(260, 440)
    xs = np.arange(len(day_y[cal_len:]))[sl]
    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.fill_between(xs, lo_n[sl], hi_n[sl], color=QEVORA_PALETTE["accent"], alpha=0.25, label="Vol-Normalized ACI (90%)")
    ax.plot(xs, day_p[cal_len:][sl] + q_stat, linestyle="--", color=QEVORA_PALETTE["charcoal"], linewidth=1.2, label="Static Conformal Bound")
    ax.plot(xs, day_p[cal_len:][sl] - q_stat, linestyle="--", color=QEVORA_PALETTE["charcoal"], linewidth=1.2)
    ax.plot(xs, day_y[cal_len:][sl], color=QEVORA_PALETTE["charcoal"], linewidth=1.0, alpha=0.9, label="Realized Return")
    ax.set_xlabel("Holdout Trading Day Index (2020 Regime Shock Window)")
    ax.set_ylabel("Cross-Sectional Mean Excess Return (%)")
    ax.set_title("Dynamic Interval Expansion During 2020 Volatility Shock (Locked Holdout)")
    ax.legend(loc="lower right")
    save_publication_figure(fig, PUB_DIR / "fig04_adaptive_prediction_intervals")
    plt.close(fig)


def fig05_efficiency_pareto_frontier() -> None:
    """Plot RMSE vs. P95 inference latency from logged empirical JSON metrics."""
    files = sorted(Path("experiments/metrics").glob("ind49_*.json"))
    val_files = [f for f in files if "holdout" not in f.name]

    apply_qevora_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for f in val_files:
        data = json.loads(f.read_text())
        m = data["metrics"]
        name = data["model_name"]
        lat = m["p95_latency_ms"]
        rmse_val = m["rmse"]
        color = QEVORA_PALETTE["accent"] if "Drift" in name else QEVORA_PALETTE["charcoal"]
        marker = "D" if "LightGBM" in name else ("o" if "Ridge" in name else "s")
        ax.scatter(lat, rmse_val, color=color, marker=marker, s=70, zorder=3)
        ax.annotate(f" {name}", (lat, rmse_val), fontsize=8.5, va="center")

    ax.set_xlabel("P95 Per-Day Inference Latency (ms)")
    ax.set_ylabel("Out-of-Sample RMSE (%)")
    ax.set_title("Accuracy–Latency Frontier (49-Industry Panel, 1995–2018)")
    save_publication_figure(fig, PUB_DIR / "fig05_efficiency_pareto_frontier")
    plt.close(fig)


def main() -> None:
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    fig01_feature_correlation_matrix()
    fig02_response_distribution_tails()
    fig03_regime_volatility_psi()
    fig04_adaptive_prediction_intervals()
    fig05_efficiency_pareto_frontier()
    print(f"Generated 5 publication figures (SVG/PDF/300-DPI PNG) in {PUB_DIR}")


if __name__ == "__main__":
    main()
