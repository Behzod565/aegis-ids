# Machine Learning Research

Implemented research modules include preprocessing, supervised learning, dataset loading, group-aware splitting, evaluation, anomaly-detection experiments, explainability, and calibration analysis.

The primary evaluated classifier is a frozen HistGradientBoosting model:

`models/phase3_hist_gradient/model.joblib`

Its SHA-256 checksum is recorded in `models/phase3_hist_gradient/model.sha256`. The binary is excluded from Git.

Fit preprocessing only on training data. Use validation data for analysis. Do not tune using the Phase 9 held-out test results.

Research phases 3–14 are documented in `reports/`. Phase 15 will investigate external-dataset generalization.
