# SIGNAL Research Rules
- Always enforce chronological ordering and embargo gaps in time-series splits.
- Never leak future targets or post-split statistics into feature engineering or conformal calibration.
- Clearly tag synthetic sanity checks as `[SYNTHETIC]` and never present them as empirical financial results.
- Keep `src/signal_lab/` modular, typed, and unit-tested.
