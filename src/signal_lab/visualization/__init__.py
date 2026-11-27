"""SIGNAL.VISUALIZATION: Qevora visual identity and multi-format figure export."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

QEVORA_PALETTE = {
    "accent": "#E06D2B",
    "charcoal": "#22252A",
    "cream": "#FAF7F2",
    "white": "#FFFFFF",
    "muted": "#6B7280",
}


def apply_qevora_style() -> None:
    """Apply restrained Qevora matplotlib styling legible in both color and grayscale."""
    plt.rcParams.update(
        {
            "figure.facecolor": QEVORA_PALETTE["white"],
            "axes.facecolor": QEVORA_PALETTE["cream"],
            "axes.edgecolor": QEVORA_PALETTE["charcoal"],
            "axes.labelcolor": QEVORA_PALETTE["charcoal"],
            "text.color": QEVORA_PALETTE["charcoal"],
            "xtick.color": QEVORA_PALETTE["charcoal"],
            "ytick.color": QEVORA_PALETTE["charcoal"],
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def save_publication_figure(
    fig: Figure,
    stem: str | Path,
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Save figure in SVG, PDF, and 300-DPI PNG formats."""
    base = Path(stem)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        out = base.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight")
        saved.append(out)
    return saved
