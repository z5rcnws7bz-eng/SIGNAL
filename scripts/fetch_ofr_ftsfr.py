"""Fetch public U.S. Treasury OFR FTSFR benchmark series (Federal Reserve GSW Yield Curve)."""

from __future__ import annotations

import io
from pathlib import Path

import polars as pl
import requests

FED_GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"


def fetch_fed_yield_curve(out_path: str | Path = "data/external/ofr_ftsfr/fed_yield_curve.parquet") -> Path:
    """Download Federal Reserve GSW zero-coupon Treasury yield curve (OFR FTSFR fed_yield_curve)."""
    resp = requests.get(FED_GSW_URL, timeout=60)
    resp.raise_for_status()

    lines = resp.text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    csv_text = "\n".join(lines[header_idx:])

    df = pl.read_csv(io.StringIO(csv_text), null_values=["NA", "NaN", ""], infer_schema_length=10000)
    keep_cols = ["Date", "SVENY01", "SVENY02", "SVENY05", "SVENY10", "SVENY20", "SVENY30"]
    available = [c for c in keep_cols if c in df.columns]
    clean = (
        df.select(available)
        .rename({"Date": "date"})
        .with_columns(
            [pl.col("date").str.strptime(pl.Date, "%Y-%m-%d")]
            + [pl.col(c).cast(pl.Float64) for c in available if c != "Date"]
        )
        .sort("date")
        .drop_nulls(["SVENY02", "SVENY10"])
    )

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(target)
    print(f"Saved OFR FTSFR fed_yield_curve: {clean.height} rows -> {target}")
    return target


if __name__ == "__main__":
    fetch_fed_yield_curve()
