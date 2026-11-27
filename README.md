# SIGNAL — Adaptive Financial Intelligence

**Division**: `qevora.finance`  
**Formal Manuscript Title**: *Adaptive Financial Machine Learning Under Distribution Shift: Uncertainty-Aware Forecasting and Regime Generalization in Nonstationary Markets*

## Research Overview
SIGNAL investigates whether uncertainty-aware, drift-adaptive machine learning can improve out-of-sample financial forecasting and predictive reliability under nonstationary market conditions compared with static and scheduled-retraining architectures—at comparable computational and prediction-coverage budgets.

### Core Modules (`src/signal_lab/`)
- `ingestion`: Data acquisition, provenance manifests, and schema/integrity audits
- `features`: Causal, leakage-safe lagged and rolling financial features
- `regimes`: Distribution shift detection (PSI, KS, rolling volatility) and latent regime modeling
- `models`: Zero, Ridge, gradient boosting, neural, and online learning baselines
- `uncertainty`: Split conformal prediction and Adaptive Conformal Inference (ACI)
- `adaptation`: Budget-aware drift-triggered vs. scheduled retraining
- `decision`: Selective prediction, confidence thresholding, and risk-coverage abstention
- `evaluation`: Official Jane Street weighted zero-mean $R_w^2$, Rank IC, coverage/width, and chronological walk-forward splits
- `visualization`: Qevora-styled publication figures (SVG, PDF, 300-DPI PNG)

## Primary Datasets
1. **Dataset A (Primary)**: [Jane Street Real-Time Market Data Forecasting](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) — production-derived anonymized intraday market data (`responder_6`, weighted zero-mean $R_w^2$).
2. **Dataset B (External Validation 1)**: [U.S. Treasury OFR Financial Time-Series Forecasting Repository (FTSFR)](https://github.com/jmbejara/ftsfr) — standardized multi-market forecasting benchmark.
3. **Dataset C (External Validation 2 — Economic Regimes)**: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) — Fama-French Factors & Industry Portfolios for interpretable multi-decade macroeconomic regime validation (GFC 2008, COVID-19 2020, 2022 rate cycle).

## Quickstart
```bash
uv sync --extra dev
uv run pytest
```

See [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) and [NOTEBOOK_INDEX.md](NOTEBOOK_INDEX.md) for the full 30-notebook experimental roadmap.
