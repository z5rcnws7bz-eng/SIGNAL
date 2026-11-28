"""SIGNAL.FEATURE: Strictly causal, leakage-safe financial feature engineering."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl


def add_causal_rolling_features(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    windows: Sequence[int] = (5, 20),
    group_col: str | None = "symbol_id",
    order_cols: Sequence[str] = ("date_id", "time_id"),
) -> pl.DataFrame:
    """Compute strictly causal rolling mean and std using only observations up to t-1.

    Shifting by 1 before rolling ensures zero contemporary or future target/feature leakage.
    """
    sort_cols = [c for c in order_cols if c in df.columns]
    if sort_cols:
        df = df.sort(sort_cols)

    exprs: list[pl.Expr] = []
    for col in feature_cols:
        base = pl.col(col).shift(1)
        if group_col and group_col in df.columns:
            base = base.over(group_col)
        for w in windows:
            mean_expr = base.rolling_mean(window_size=w, min_samples=1)
            std_expr = base.rolling_std(window_size=w, min_samples=2).fill_null(0.0)
            exprs.append(mean_expr.alias(f"{col}_rmean_{w}"))
            exprs.append(std_expr.alias(f"{col}_rstd_{w}"))

    return df.with_columns(exprs)


def add_lagged_responder_features(
    df: pl.DataFrame,
    responder_cols: Sequence[str] = ("responder_0", "responder_3", "responder_6", "responder_7", "responder_8"),
    lag_days: int = 1,
) -> pl.DataFrame:
    """Attach strictly causal prior-day responder statistics per symbol_id.

    Replicates Jane Street's lags.parquet contract: only information from
    date_id - lag_days is joined onto date_id, guaranteeing zero intraday leakage.
    """
    avail = [c for c in responder_cols if c in df.columns]
    if not avail:
        return df

    daily_stats = (
        df.group_by(["date_id", "symbol_id"])
        .agg(
            [pl.col(c).mean().alias(f"{c}_lag{lag_days}_dmean") for c in avail]
            + [pl.col(c).last().alias(f"{c}_lag{lag_days}_dlast") for c in avail]
        )
        .with_columns((pl.col("date_id") + lag_days).alias("date_id"))
    )
    lag_cols = [c for c in daily_stats.columns if c not in ("date_id", "symbol_id")]
    return df.join(daily_stats, on=["date_id", "symbol_id"], how="left").with_columns(
        [pl.col(c).fill_null(0.0) for c in lag_cols]
    )
