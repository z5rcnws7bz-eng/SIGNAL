"""Memory-bounded DuckDB inspector and date_id summary for Jane Street Parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def inspect_jane_street_parquet(parquet_glob: str, memory_limit_gb: int = 8) -> None:
    """Summarize row counts, date_id range, and symbol count without loading into RAM."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit_gb}GB'")
    summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            MIN(date_id) AS min_date_id,
            MAX(date_id) AS max_date_id,
            COUNT(DISTINCT date_id) AS n_dates,
            COUNT(DISTINCT symbol_id) AS n_symbols
        FROM read_parquet('{parquet_glob}')
        """
    ).fetchdf()
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Jane Street Parquet partitions safely.")
    parser.add_argument(
        "--glob",
        default="data/raw/jane_street/train.parquet/**/*.parquet",
        help="Glob pattern for Jane Street Parquet files.",
    )
    parser.add_argument("--memory-gb", type=int, default=8, help="DuckDB memory cap in GB.")
    args = parser.parse_args()

    if not any(Path(".").glob(args.glob)):
        print(f"No Parquet files matched '{args.glob}'. Download from Kaggle first.")
        return
    inspect_jane_street_parquet(args.glob, memory_limit_gb=args.memory_gb)


if __name__ == "__main__":
    main()
