"""SIGNAL.LAB: Reproducible experiment manifest and telemetry logger."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _current_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def log_experiment_run(
    run_id: str,
    model_name: str,
    dataset_name: str,
    metrics: dict[str, float],
    config: dict[str, Any] | None = None,
    output_dir: str | Path = "experiments/metrics",
    seed: int = 42,
    is_synthetic: bool = False,
) -> Path:
    """Write a structured JSON experiment manifest for downstream figures and tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.json"

    payload = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _current_git_sha(),
        "model_name": model_name,
        "dataset_name": dataset_name,
        "is_synthetic": is_synthetic,
        "seed": seed,
        "hardware": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "config": config or {},
        "metrics": metrics,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
