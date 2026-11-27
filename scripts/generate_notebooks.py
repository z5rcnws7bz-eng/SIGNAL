"""Generate the 30 structured SIGNAL research notebooks across 6 phases."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = ROOT / "notebooks"

NOTEBOOK_SPECS: list[dict[str, str]] = [
    # Phase I — Scientific foundations
    {
        "dir": "01_foundations",
        "file": "00_research_protocol.ipynb",
        "title": "00 — Research Protocol & Preregistered Evaluation",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Establish the preregistered research questions, central hypothesis, evaluation metrics, and leakage-prevention rules for SIGNAL.",
        "math": r"$$R_w^2 = 1 - \frac{\sum_{i=1}^n w_i (y_i - \hat{y}_i)^2}{\sum_{i=1}^n w_i y_i^2}$$",
        "code": (
            "from pathlib import Path\n"
            "import yaml\n"
            "from signal_lab.evaluation.metrics import weighted_zero_mean_r2\n\n"
            "cfg_path = next(\n"
            "    p / 'configs/evaluation.yaml'\n"
            "    for p in (Path.cwd(), *Path.cwd().parents)\n"
            "    if (p / 'configs/evaluation.yaml').exists()\n"
            ")\n"
            "eval_cfg = yaml.safe_load(cfg_path.read_text())\n"
            "print('Primary metric:', eval_cfg['evaluation']['primary_metric'])\n"
            "print('Secondary metrics:', eval_cfg['evaluation']['secondary_metrics'])\n"
        ),
    },
    {
        "dir": "01_foundations",
        "file": "01_literature_review.ipynb",
        "title": "01 — Literature Review & Scientific Gaps",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Synthesize prior work on financial nonstationarity, online learning, adaptive conformal inference (Gibbs & Candes, 2021), and selective prediction.",
        "math": r"$$\alpha_{t+1} = \alpha_t + \gamma (\alpha - \mathbb{I}\{y_t \notin \hat{C}_t(x_t)\})$$",
        "code": (
            "from signal_lab.uncertainty import AdaptiveConformalPredictor\n\n"
            "aci = AdaptiveConformalPredictor(alpha=0.10, gamma=0.05)\n"
            "print('Initialized ACI target alpha:', aci.target_alpha)\n"
        ),
    },
    {
        "dir": "01_foundations",
        "file": "02_data_acquisition.ipynb",
        "title": "02 — Data Acquisition & Provenance Manifest",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Document and verify provenance, licensing, and local storage paths for Dataset A (Jane Street), Dataset B (OFR FTSFR), and Dataset C (Kenneth French Data Library).",
        "math": r"$$\mathcal{D}_A \perp \mathcal{D}_B \perp \mathcal{D}_C \quad (\text{Independent experimental benchmarks})$$",
        "code": (
            "from signal_lab.ingestion import (\n"
            "    JANE_STREET_MANIFEST,\n"
            "    OFR_FTSFR_MANIFEST,\n"
            "    KENNETH_FRENCH_MANIFEST,\n"
            ")\n\n"
            "for m in (JANE_STREET_MANIFEST, OFR_FTSFR_MANIFEST, KENNETH_FRENCH_MANIFEST):\n"
            "    print(f'{m.name}: target={m.target_col}, anonymized={m.anonymized}, url={m.source_url}')\n"
        ),
    },
    {
        "dir": "01_foundations",
        "file": "03_data_integrity_audit.ipynb",
        "title": "03 — Data Integrity Audit",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Audit schema completeness, missingness, duplicate keys, and timestamp monotonicity using memory-efficient Polars operations.",
        "math": r"$$\text{Integrity}(D) = (\text{Missingness}, \text{DuplicateKeys}, \text{MonotonicTime})$$",
        "code": (
            "import polars as pl\n"
            "from signal_lab.ingestion import audit_dataframe_integrity\n\n"
            "# [SYNTHETIC] Sanity check of integrity audit pipeline\n"
            "synthetic_df = pl.DataFrame({\n"
            "    'date_id': [1, 1, 2], 'time_id': [0, 1, 0], 'symbol_id': [10, 10, 10],\n"
            "    'responder_6': [0.01, -0.02, 0.03], 'weight': [1.0, 1.2, 0.8]\n"
            "})\n"
            "report = audit_dataframe_integrity(\n"
            "    synthetic_df,\n"
            "    required_cols=['date_id', 'time_id', 'symbol_id', 'responder_6', 'weight'],\n"
            "    key_cols=['date_id', 'time_id', 'symbol_id'],\n"
            ")\n"
            "print('[SYNTHETIC] Audit report:', report)\n"
        ),
    },
    {
        "dir": "01_foundations",
        "file": "04_exploratory_data_analysis.ipynb",
        "title": "04 — Exploratory Data Analysis",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Characterize heavy tails, heteroskedasticity, missingness structure, and cross-sectional correlation patterns.",
        "math": r"$$\kappa = \frac{\mathbb{E}[(y - \mu)^4]}{\sigma^4} \quad (\text{Excess kurtosis diagnostic})$$",
        "code": (
            "import numpy as np\n"
            "from scipy.stats import kurtosis\n\n"
            "# [SYNTHETIC] Placeholder diagnostic until raw Parquet files are acquired locally\n"
            "rng = np.random.default_rng(42)\n"
            "y_synth = rng.standard_t(df=4, size=2000) * 0.01\n"
            "print(f'[SYNTHETIC] Sample excess kurtosis: {kurtosis(y_synth):.2f}')\n"
        ),
    },
    {
        "dir": "01_foundations",
        "file": "05_temporal_splits_and_leakage.ipynb",
        "title": "05 — Chronological Splits & Leakage Verification",
        "phase": "Phase I: Scientific Foundations",
        "status": "RUNNABLE",
        "objective": "Construct and unit-verify strictly chronological walk-forward splits with embargo gaps and a locked final holdout.",
        "math": r"$$t_{\text{train}}^{\max} + \Delta_{\text{embargo}} < t_{\text{val}}^{\min}$$",
        "code": (
            "import numpy as np\n"
            "from signal_lab.evaluation.splits import walk_forward_splits\n\n"
            "dates = np.repeat(np.arange(150), 4)\n"
            "for split in walk_forward_splits(dates, n_splits=4, val_size=15, embargo_days=2, min_train_days=60):\n"
            "    print(f'Fold {split.fold}: train_days=[{dates[split.train_idx].min()}..{dates[split.train_idx].max()}], '\n"
            "          f'val_days=[{dates[split.val_idx].min()}..{dates[split.val_idx].max()}]')\n"
        ),
    },
    # Phase II — Statistical and ML baselines
    {
        "dir": "02_baselines",
        "file": "06_financial_feature_engineering.ipynb",
        "title": "06 — Causal Financial Feature Engineering",
        "phase": "Phase II: Statistical & ML Baselines",
        "status": "RUNNABLE",
        "objective": "Construct strictly causal lagged and rolling features that respect delayed label availability.",
        "math": r"$$\bar{x}_{t, w} = \frac{1}{w} \sum_{k=1}^{w} x_{t-k} \quad (\text{strictly } \mathcal{F}_{t-1}\text{-measurable})$$",
        "code": (
            "import polars as pl\n"
            "from signal_lab.features import add_causal_rolling_features\n\n"
            "df = pl.DataFrame({\n"
            "    'date_id': [1, 2, 3, 4, 5], 'time_id': [0, 0, 0, 0, 0],\n"
            "    'symbol_id': [0, 0, 0, 0, 0], 'feature_00': [1.0, 2.0, 3.0, 4.0, 5.0]\n"
            "})\n"
            "print(add_causal_rolling_features(df, ['feature_00'], windows=(2, 3)))\n"
        ),
    },
    {
        "dir": "02_baselines",
        "file": "07_statistical_baselines.ipynb",
        "title": "07 — Statistical Baselines (Zero, Ridge, Online SGD)",
        "phase": "Phase II: Statistical & ML Baselines",
        "status": "RUNNABLE",
        "objective": "Benchmark Zero prediction, L2-regularized Ridge regression, and incremental Online SGD under matched evaluation.",
        "math": r"$$\hat{\beta}_{\text{Ridge}} = \arg\min_\beta \|y - X\beta\|_2^2 + \lambda \|\beta\|_2^2$$",
        "code": (
            "import numpy as np\n"
            "from signal_lab.models import ZeroBaseline, RidgeBaseline, OnlineSGDBaseline\n"
            "from signal_lab.evaluation.metrics import weighted_zero_mean_r2\n\n"
            "# [SYNTHETIC] Baseline verification\n"
            "rng = np.random.default_rng(42)\n"
            "X = rng.normal(size=(300, 5))\n"
            "y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + 0.5 * rng.normal(size=300)\n"
            "for name, model in [('Zero', ZeroBaseline()), ('Ridge', RidgeBaseline()), ('OnlineSGD', OnlineSGDBaseline())]:\n"
            "    model.fit(X[:200], y[:200])\n"
            "    r2 = weighted_zero_mean_r2(y[200:], model.predict(X[200:]))\n"
            "    print(f'[SYNTHETIC] {name} R_w^2 = {r2:.4f}')\n"
        ),
    },
    # Remaining 22 notebooks (08..29) explicitly marked UNIMPLEMENTED templates
    {"dir": "02_baselines", "file": "08_gradient_boosting.ipynb", "title": "08 — Gradient Boosting (LightGBM & XGBoost)", "phase": "Phase II: Statistical & ML Baselines", "status": "UNIMPLEMENTED", "objective": "Evaluate LightGBM and XGBoost tabular baselines on walk-forward splits."},
    {"dir": "02_baselines", "file": "09_neural_network_baselines.ipynb", "title": "09 — Neural Network Baselines (MLP)", "phase": "Phase II: Statistical & ML Baselines", "status": "UNIMPLEMENTED", "objective": "Evaluate regularized tabular MLP architectures with CPU/MPS fallback."},
    {"dir": "02_baselines", "file": "10_sequential_forecasting.ipynb", "title": "10 — Sequential Forecasting (GRU)", "phase": "Phase II: Statistical & ML Baselines", "status": "UNIMPLEMENTED", "objective": "Evaluate GRU recurrent models on intraday temporal sequences."},
    {"dir": "02_baselines", "file": "11_transformer_forecasting.ipynb", "title": "11 — Transformer Forecasting (PatchTST)", "phase": "Phase II: Statistical & ML Baselines", "status": "UNIMPLEMENTED", "objective": "Evaluate patched temporal transformer architectures under memory constraints."},
    {"dir": "03_market_regimes", "file": "12_distribution_shift_detection.ipynb", "title": "12 — Distribution Shift Detection", "phase": "Phase III: Market Regime Intelligence", "status": "UNIMPLEMENTED", "objective": "Detect covariate and residual drift via PSI, KS tests, and change-point detection."},
    {"dir": "03_market_regimes", "file": "13_market_regime_modeling.ipynb", "title": "13 — Market Regime Modeling", "phase": "Phase III: Market Regime Intelligence", "status": "UNIMPLEMENTED", "objective": "Identify latent statistical market states (volatility/correlation regimes)."},
    {"dir": "03_market_regimes", "file": "14_regime_generalization.ipynb", "title": "14 — Regime Generalization Analysis", "phase": "Phase III: Market Regime Intelligence", "status": "UNIMPLEMENTED", "objective": "Measure model degradation and worst-regime error across chronological shifts."},
    {"dir": "03_market_regimes", "file": "15_mixture_of_experts.ipynb", "title": "15 — Regime-Conditioned Mixture of Experts", "phase": "Phase III: Market Regime Intelligence", "status": "UNIMPLEMENTED", "objective": "Test whether regime-conditioned gating improves out-of-sample stability."},
    {"dir": "04_adaptive_intelligence", "file": "16_predictive_uncertainty.ipynb", "title": "16 — Predictive Uncertainty Estimation", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Compare quantile regression and ensemble dispersion uncertainty estimates."},
    {"dir": "04_adaptive_intelligence", "file": "17_conformal_prediction.ipynb", "title": "17 — Static Split Conformal Prediction", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Evaluate static conformal intervals under nonstationary financial streams."},
    {"dir": "04_adaptive_intelligence", "file": "18_adaptive_conformal_inference.ipynb", "title": "18 — Adaptive Conformal Inference (ACI)", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Implement and evaluate online ACI calibration under delayed feedback."},
    {"dir": "04_adaptive_intelligence", "file": "19_online_learning.ipynb", "title": "19 — Incremental Online Learning", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Evaluate incremental model updates under strict update and memory budgets."},
    {"dir": "04_adaptive_intelligence", "file": "20_drift_triggered_retraining.ipynb", "title": "20 — Drift-Triggered vs. Scheduled Retraining", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Compare drift-triggered retraining against fixed-schedule retraining at matched budgets."},
    {"dir": "04_adaptive_intelligence", "file": "21_selective_prediction.ipynb", "title": "21 — Selective Prediction & Abstention", "phase": "Phase IV: Adaptive AI & Predictive Uncertainty", "status": "UNIMPLEMENTED", "objective": "Evaluate risk-coverage curves and abstention thresholds using calibrated uncertainty."},
    {"dir": "05_validation", "file": "22_external_benchmark_validation.ipynb", "title": "22 — External Benchmark Validation (OFR FTSFR & Kenneth French)", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Run independent validation on OFR FTSFR and Kenneth French Data Library."},
    {"dir": "05_validation", "file": "23_controlled_stress_testing.ipynb", "title": "23 — Controlled Stress Testing", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Stress-test adaptation and uncertainty under synthetic shifts, missingness, and noise."},
    {"dir": "05_validation", "file": "24_model_ablation_studies.ipynb", "title": "24 — Model Ablation Studies", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Isolate contributions of regime detection, adaptation, and ACI calibration."},
    {"dir": "05_validation", "file": "25_statistical_significance.ipynb", "title": "25 — Statistical Significance Testing", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Compute paired block bootstrap confidence intervals and hypothesis tests."},
    {"dir": "05_validation", "file": "26_computational_efficiency.ipynb", "title": "26 — Computational Efficiency & Latency", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Benchmark P95/P99 inference latency, peak memory, and adaptation cost."},
    {"dir": "05_validation", "file": "27_locked_final_evaluation.ipynb", "title": "27 — Locked Final Chronological Holdout", "phase": "Phase V: Scientific Validation", "status": "UNIMPLEMENTED", "objective": "Execute single-pass evaluation on the untouched chronological holdout."},
    {"dir": "06_publication", "file": "28_publication_figures.ipynb", "title": "28 — Publication Figures (SVG, PDF, 300-DPI PNG)", "phase": "Phase VI: Publication", "status": "UNIMPLEMENTED", "objective": "Generate final Qevora-styled manuscript figures from saved empirical outputs."},
    {"dir": "06_publication", "file": "29_manuscript_assembly.ipynb", "title": "29 — Manuscript Assembly & Reproducibility Checklist", "phase": "Phase VI: Publication", "status": "UNIMPLEMENTED", "objective": "Assemble LaTeX tables, seed manifests, and reproducibility verification."},
]


def _md_cell(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code_cell(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook(spec: dict[str, str]) -> dict[str, object]:
    status_badge = (
        "**[STATUS: SCAFFOLDED — RUNNABLE BASELINE/PROTOCOL]**"
        if spec["status"] == "RUNNABLE"
        else "**[STATUS: UNIMPLEMENTED — TEMPLATE ONLY; NO EMPIRICAL RESULTS POPULATED]**"
    )
    math_block = spec.get("math", "$$\\text{See RESEARCH\\_PROTOCOL.md for formal definitions.}$$")
    code_block = spec.get(
        "code",
        (
            "# TODO: Implement experiment after Phase I & II prerequisites are verified.\n"
            "raise NotImplementedError('Experiment not yet implemented; do not fabricate results.')\n"
        ),
    )

    cells = [
        _md_cell(f"# {spec['title']}\n\n**Phase**: {spec['phase']}  \n{status_badge}"),
        _md_cell(f"## 1. Scientific Objective\n{spec['objective']}"),
        _md_cell(f"## 2. Mathematical Foundations\n{math_block}"),
        _md_cell("## 3. Methodological Explanations\nDescribe leakage controls, delayed-label assumptions, and matched computational budgets."),
        _md_cell("## 4. Implementation\nAll reusable logic is imported from `src/signal_lab/`."),
        _code_cell(code_block),
        _md_cell("## 5. Reproducible Experiments\nRecord random seeds, dataset partitions, and hardware metadata in `experiments/logs/`."),
        _md_cell("## 6. Scientific Visualizations\nExport figures via `signal_lab.visualization.save_publication_figure` (SVG, PDF, 300-DPI PNG)."),
        _md_cell("## 7. Results Interpretation\n*Pending empirical execution. Do not populate with fabricated findings.*"),
        _md_cell("## 8. Limitations\nDocument data anonymization constraints, delayed-label assumptions, and compute limits."),
        _md_cell("## 9. References\n- Gibbs, I., & Candes, E. (2021). Adaptive Conformal Inference Under Distribution Shift. *NeurIPS*.\n- U.S. Treasury OFR (2026). *Time-Series Forecasting Methods for Financial Markets*."),
        _md_cell("## 10. Saved Experimental Outputs\nOutputs are written to `experiments/metrics/`, `experiments/predictions/`, and `artifacts/figures/`."),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    assert len(NOTEBOOK_SPECS) == 30, f"Expected 30 notebooks, got {len(NOTEBOOK_SPECS)}"
    for spec in NOTEBOOK_SPECS:
        out_path = NOTEBOOKS_DIR / spec["dir"] / spec["file"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(build_notebook(spec), indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(NOTEBOOK_SPECS)} notebooks under {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()
