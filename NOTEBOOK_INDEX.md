# NOTEBOOK_INDEX.md — 30-Notebook Experimental Roadmap

| # | Phase | Filename | Purpose | Status |
|---|---|---|---|---|
| 00 | I. Foundations | `notebooks/01_foundations/00_research_protocol.ipynb` | Research questions, hypotheses, preregistered evaluation | Scaffolded (Runnable) |
| 01 | I. Foundations | `notebooks/01_foundations/01_literature_review.ipynb` | Existing research and scientific gaps | Scaffolded (Runnable) |
| 02 | I. Foundations | `notebooks/01_foundations/02_data_acquisition.ipynb` | Download and verify dataset provenance (JS, OFR, French) | Scaffolded (Runnable) |
| 03 | I. Foundations | `notebooks/01_foundations/03_data_integrity_audit.ipynb` | Missingness, duplicates, schema and distributions | Scaffolded (Runnable) |
| 04 | I. Foundations | `notebooks/01_foundations/04_exploratory_data_analysis.ipynb` | Statistical characteristics of financial data | Scaffolded (Runnable) |
| 05 | I. Foundations | `notebooks/01_foundations/05_temporal_splits_and_leakage.ipynb` | Chronological splits and leakage verification | Scaffolded (Runnable) |
| 06 | II. Baselines | `notebooks/02_baselines/06_financial_feature_engineering.ipynb` | Causal lagged and rolling features | Scaffolded (Runnable) |
| 07 | II. Baselines | `notebooks/02_baselines/07_statistical_baselines.ipynb` | Zero, historical mean, Ridge, online SGD | Scaffolded (Runnable) |
| 08 | II. Baselines | `notebooks/02_baselines/08_gradient_boosting.ipynb` | LightGBM and XGBoost | Unimplemented (Template) |
| 09 | II. Baselines | `notebooks/02_baselines/09_neural_network_baselines.ipynb` | MLP tabular neural baseline | Unimplemented (Template) |
| 10 | II. Baselines | `notebooks/02_baselines/10_sequential_forecasting.ipynb` | GRU-based temporal modeling | Unimplemented (Template) |
| 11 | II. Baselines | `notebooks/02_baselines/11_transformer_forecasting.ipynb` | PatchTST temporal transformer | Unimplemented (Template) |
| 12 | III. Regimes | `notebooks/03_market_regimes/12_distribution_shift_detection.ipynb` | Feature and residual drift measurements | Unimplemented (Template) |
| 13 | III. Regimes | `notebooks/03_market_regimes/13_market_regime_modeling.ipynb` | Latent statistical market states | Unimplemented (Template) |
| 14 | III. Regimes | `notebooks/03_market_regimes/14_regime_generalization.ipynb` | Performance across chronological regime changes | Unimplemented (Template) |
| 15 | III. Regimes | `notebooks/03_market_regimes/15_mixture_of_experts.ipynb` | Regime-conditioned model specialization | Unimplemented (Template) |
| 16 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/16_predictive_uncertainty.ipynb` | Quantile forecasts and ensemble uncertainty | Unimplemented (Template) |
| 17 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/17_conformal_prediction.ipynb` | Static prediction interval calibration | Unimplemented (Template) |
| 18 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/18_adaptive_conformal_inference.ipynb` | Online interval calibration under shift | Unimplemented (Template) |
| 19 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/19_online_learning.ipynb` | Incremental model updates | Unimplemented (Template) |
| 20 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/20_drift_triggered_retraining.ipynb` | Adaptive versus scheduled retraining | Unimplemented (Template) |
| 21 | IV. Adaptive AI | `notebooks/04_adaptive_intelligence/21_selective_prediction.ipynb` | Confidence thresholds and risk-coverage curves | Unimplemented (Template) |
| 22 | V. Validation | `notebooks/05_validation/22_external_benchmark_validation.ipynb` | Separate OFR FTSFR & Kenneth French experiments | Unimplemented (Template) |
| 23 | V. Validation | `notebooks/05_validation/23_controlled_stress_testing.ipynb` | Synthetic shifts, missing data, increased noise | Unimplemented (Template) |
| 24 | V. Validation | `notebooks/05_validation/24_model_ablation_studies.ipynb` | Component contribution ablations | Unimplemented (Template) |
| 25 | V. Validation | `notebooks/05_validation/25_statistical_significance.ipynb` | Paired block bootstrap and forecast comparisons | Unimplemented (Template) |
| 26 | V. Validation | `notebooks/05_validation/26_computational_efficiency.ipynb` | Inference latency, memory, and retraining cost | Unimplemented (Template) |
| 27 | V. Validation | `notebooks/05_validation/27_locked_final_evaluation.ipynb` | Final untouched chronological holdout | Unimplemented (Template) |
| 28 | VI. Publication | `notebooks/06_publication/28_publication_figures.ipynb` | Generate final manuscript figures from saved results | Unimplemented (Template) |
| 29 | VI. Publication | `notebooks/06_publication/29_manuscript_assembly.ipynb` | Consolidated tables, results, reproducibility checklist | Unimplemented (Template) |
