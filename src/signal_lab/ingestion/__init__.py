"""SIGNAL.INGEST: Dataset manifests, provenance tracking, and schema integrity audits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class DatasetManifest:
    """Metadata describing provenance and schema expectations for a benchmark dataset."""

    name: str
    source_url: str
    target_col: str
    time_cols: tuple[str, ...]
    weight_col: str | None = None
    entity_col: str | None = None
    anonymized: bool = False


JANE_STREET_MANIFEST = DatasetManifest(
    name="jane_street",
    source_url="https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting",
    target_col="responder_6",
    time_cols=("date_id", "time_id"),
    weight_col="weight",
    entity_col="symbol_id",
    anonymized=True,
)

OFR_FTSFR_MANIFEST = DatasetManifest(
    name="ofr_ftsfr",
    source_url="https://github.com/jmbejara/ftsfr",
    target_col="return",
    time_cols=("date",),
    entity_col="series_id",
    anonymized=False,
)

KENNETH_FRENCH_MANIFEST = DatasetManifest(
    name="kenneth_french",
    source_url="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    target_col="excess_return",
    time_cols=("date",),
    entity_col="portfolio",
    anonymized=False,
)


def audit_dataframe_integrity(
    df: pl.DataFrame | pl.LazyFrame,
    required_cols: Sequence[str],
    key_cols: Sequence[str] | None = None,
) -> dict[str, object]:
    """Run lightweight schema, missingness, and duplicate-key checks using Polars."""
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    missing_cols = [col for col in required_cols if col not in frame.columns]
    null_counts = {
        col: int(frame.select(pl.col(col).null_count()).item())
        for col in frame.columns
        if col in required_cols
    }
    duplicate_keys = 0
    if key_cols and all(c in frame.columns for c in key_cols):
        duplicate_keys = int(frame.height - frame.unique(subset=list(key_cols)).height)

    return {
        "n_rows": frame.height,
        "n_cols": frame.width,
        "missing_required_cols": missing_cols,
        "null_counts": null_counts,
        "duplicate_key_rows": duplicate_keys,
    }
