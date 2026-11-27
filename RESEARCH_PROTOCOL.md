# RESEARCH_PROTOCOL.md — Preregistered Experimental Protocol

## 1. Title & Identity
- **Formal Title**: *Adaptive Financial Machine Learning Under Distribution Shift: Uncertainty-Aware Forecasting and Regime Generalization in Nonstationary Markets*
- **Project Identity**: SIGNAL (`qevora.finance`)

## 2. Research Questions
- **Primary RQ**: Can uncertainty-aware, drift-adaptive machine learning improve out-of-sample financial forecasting and predictive reliability under changing market conditions compared with static forecasting architectures?
- **RQ2**: Can models detect distribution shifts before substantial forecasting degradation occurs?
- **RQ3**: Does adaptive learning outperform conventional scheduled retraining at matched computational budgets?
- **RQ4**: Can calibrated uncertainty identify predictions that are especially likely to be inaccurate (selective prediction / abstention)?
- **RQ5**: Do improvements generalize across independent financial datasets and historical market regimes?
- **RQ6**: Can the system achieve these improvements without excessively increasing latency, memory, or adaptation cost?

## 3. Central Hypothesis
Adaptive forecasting models combining regime detection, incremental learning, and uncertainty calibration will demonstrate improved robustness during distribution shifts compared with static models, at comparable computational and prediction-coverage budgets. *(This is a hypothesis to test, not a predetermined result.)*

## 4. Datasets & Separation Policy
Datasets A, B, and C are **never pooled into a single mixed model**. Each serves a distinct scientific role:
- **Dataset A**: Jane Street Real-Time Market Data Forecasting (anonymized high-frequency cross-sectional/temporal benchmark).
- **Dataset B**: U.S. Treasury OFR FTSFR (standardized public multi-market return forecasting benchmark).
- **Dataset C**: Kenneth R. French Data Library (Fama-French 5-Factor + Momentum + Industry Portfolios for interpretable macroeconomic regime-shift testing).

## 5. Evaluation Metrics
- **Primary Forecasting Metric (Jane Street)**:
  $$R_w^2 = 1 - \frac{\sum_{i=1}^n w_i (y_i - \hat{y}_i)^2}{\sum_{i=1}^n w_i y_i^2}$$
- **Secondary Metrics**: MAE, RMSE, Rank Information Coefficient (Spearman $\rho$), Empirical Coverage, Mean Interval Width, Worst-Regime Error, Adaptation Recovery Time, Selective Prediction Error (Risk-Coverage), P95/P99 Inference Latency, Peak Memory.

## 6. Leakage Prevention & Locked Holdout
- Strict chronological ordering (`date_id`, `time_id`).
- Causal feature windows only; delayed-label simulation enforced.
- Final chronological holdout (`notebooks/05_validation/27_locked_final_evaluation.ipynb`) remains untouched until all hyperparameters and ablations are frozen.
