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
