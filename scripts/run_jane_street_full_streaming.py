"""Out-of-core partition-by-partition streaming evaluation across all Jane Street partitions (0..9)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import psutil

from signal_lab.evaluation import log_experiment_run
from signal_lab.models import RidgeBaseline
from signal_lab.models.tree import LightGBMBaseline, XGBoostBaseline


def load_partition(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a single Jane Street partition into compact float32/float64 arrays."""
    feat_cols = [f"feature_{i:02d}" for i in range(79)]
    df = (
        pl.scan_parquet(str(path))
        .select(["date_id", "weight", "responder_6", *feat_cols])
        .with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in feat_cols])
        .collect()
    )
    return (
        df.select(feat_cols).to_numpy(),
        df["responder_6"].to_numpy().astype(np.float64),
        df["weight"].to_numpy().astype(np.float64),
        df["date_id"].to_numpy().astype(np.int64),
    )


def main() -> None:
    parts = sorted(Path("data/raw/jane_street/train.parquet").glob("partition_id=*/part-0.parquet"))
    if len(parts) < 4:
        raise RuntimeError(f"Expected >=4 partitions, found {len(parts)}")

    # Train on a bounded 300k-row subsample from partitions 0..2 (chronologically early)
    X_buf, y_buf, w_buf = [], [], []
    for p in parts[:3]:
        Xp, yp, wp, _ = load_partition(p)
        X_buf.append(Xp[-100_000:])
        y_buf.append(yp[-100_000:])
        w_buf.append(wp[-100_000:])
    X_tr = np.vstack(X_buf)
    y_tr = np.concatenate(y_buf)
    w_tr = np.concatenate(w_buf)
    del X_buf, y_buf, w_buf

    models = {
        "Ridge": RidgeBaseline(alpha=2000.0).fit(X_tr, y_tr, w_tr),
        "LightGBM": LightGBMBaseline(n_estimators=120, max_depth=5, num_leaves=31, window_size=300_000).fit(X_tr, y_tr, w_tr),
        "XGBoost": XGBoostBaseline(n_estimators=120, max_depth=5, window_size=300_000).fit(X_tr, y_tr, w_tr),
    }
    del X_tr, y_tr, w_tr

    # Stream evaluation across unseen partitions 3..9 (never loading >1 partition at a time)
    eval_parts = parts[3:]
    sse = {k: 0.0 for k in [*models.keys(), "Blend3"]}
    denom = 0.0
    total_rows = 0
    proc = psutil.Process(os.getpid())
    peak_mb = proc.memory_info().rss / (1024**2)

    for p in eval_parts:
        Xp, yp, wp, dp = load_partition(p)
        total_rows += len(yp)
        denom += float(np.sum(wp * (yp**2)))
        preds = {name: mdl.predict(Xp) for name, mdl in models.items()}
        preds["Blend3"] = (preds["Ridge"] + preds["LightGBM"] + preds["XGBoost"]) / 3.0
        for name, yhat in preds.items():
            sse[name] += float(np.sum(wp * ((yp - yhat) ** 2)))
        peak_mb = max(peak_mb, proc.memory_info().rss / (1024**2))
        print(f"  Streamed {p.parent.name} (dates {dp.min()}..{dp.max()}, rows={len(yp):,}) | peak_mem={peak_mb:.1f}MB")

    print(f"\n[EMPIRICAL] FULL OUT-OF-CORE STREAMING EVAL (partitions 3..{len(parts)-1}, total_rows={total_rows:,}, peak_mem={peak_mb:.1f}MB):")
    for name, err_sum in sse.items():
        r2_w = 1.0 - (err_sum / denom)
        print(f"  {name:<10s} | R_w^2={r2_w:+.5f}")
        log_experiment_run(
            run_id=f"js_full_stream_{name.lower()}",
            model_name=name,
            dataset_name="jane_street_full_partitions_3_9",
            metrics={"r2_weighted": r2_w, "eval_rows": float(total_rows), "peak_memory_mb": peak_mb},
            is_synthetic=False,
        )


if __name__ == "__main__":
    main()
