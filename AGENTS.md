# AGENTS.md — SIGNAL Research Project Instructions

## Identity & Scope
- **Project**: SIGNAL (`qevora.finance`)
- **Manuscript Title**: *Adaptive Financial Machine Learning Under Distribution Shift: Uncertainty-Aware Forecasting and Regime Generalization in Nonstationary Markets*
- **Package**: `src/signal_lab/`

## Scientific & Engineering Rules
1. **No Data Leakage**: All feature engineering, scaling, regime estimation, and conformal calibration MUST be strictly causal (using only information available at or before time $t$). Respect delayed label availability.
2. **Chronological Evaluation**: Never use random k-fold CV on financial time series. Use walk-forward chronological splits with explicit embargo/purge gaps and a locked final holdout.
3. **No Fabricated Results**: Never populate unfinished notebooks, manuscript abstracts, or tables with synthetic numbers presented as empirical findings. Clearly separate `[SYNTHETIC]` sanity checks from `[EMPIRICAL]` runs.
4. **Matched Computational Budgets**: Compare adaptive learning, scheduled retraining, and static models at matched update counts, memory, and latency budgets.
5. **Memory Efficiency**: Target 16 GB RAM (Apple Silicon M5 / Linux). Use Polars, DuckDB, PyArrow, and partitioned Parquet. Never load full multi-gigabyte datasets eagerly when streaming or partitioned queries suffice.
6. **Code Reuse**: Reusable logic belongs in `src/signal_lab/`, tested in `tests/`, and imported into `notebooks/`.
7. **Visual Standards**: Export publication figures as SVG, PDF, and 300-DPI PNG using the Qevora palette (warm orange `#E06D2B`, charcoal `#22252A`, cream `#FAF7F2`, white `#FFFFFF`) with grayscale-safe encodings.
