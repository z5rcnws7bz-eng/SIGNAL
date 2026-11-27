"""Download and convert Kenneth R. French Data Library daily series to Parquet."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import polars as pl
import requests

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
SERIES = {
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "ind49_daily": "49_Industry_Portfolios_daily_CSV.zip",
}


def download_french_csv(zip_filename: str) -> pl.DataFrame:
    """Fetch a Kenneth French ZIP archive and parse its numeric daily table."""
    url = f"{FRENCH_BASE_URL}/{zip_filename}"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        raw_lines = zf.read(csv_name).decode("latin-1").splitlines()

    header_idx = next(i for i, line in enumerate(raw_lines) if line.strip().startswith(","))
    data_lines = [raw_lines[header_idx]]
    for line in raw_lines[header_idx + 1 :]:
        first_token = line.split(",")[0].strip()
        if first_token.isdigit() and len(first_token) == 8:
            data_lines.append(line)
        elif len(data_lines) > 1 and not first_token:
            break

    csv_text = "\n".join(data_lines)
    df = pl.read_csv(io.StringIO(csv_text))
    first_col = df.columns[0]
    numeric_cols = [c for c in df.columns if c != first_col]
    return (
        df.rename({first_col: "date"})
        .with_columns(
            [pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d")]
            + [
                pl.when(pl.col(c).cast(pl.Utf8).str.strip_chars().cast(pl.Float64) <= -99.0)
                .then(None)
                .otherwise(pl.col(c).cast(pl.Utf8).str.strip_chars().cast(pl.Float64))
                .alias(c)
                for c in numeric_cols
            ]
        )
    )


def main(out_dir: str | Path = "data/external/kenneth_french") -> None:
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, zip_name in SERIES.items():
        df = download_french_csv(zip_name)
        out_path = target_dir / f"{name}.parquet"
        df.write_parquet(out_path)
        print(f"Saved {name}: {df.height} rows -> {out_path}")


if __name__ == "__main__":
    main()
