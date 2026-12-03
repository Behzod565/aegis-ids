# Methodology

## Experimental principles
- Separate training, validation, and test data.
- Fit transformations on training data only.
- Use validation data for model selection and threshold tuning.
- Keep the final test set untouched until final evaluation.
- Investigate duplicates and correlated records before splitting.
- Prefer time-aware or group-aware splits when dataset structure supports them.
- Record random seeds, package versions, configurations, and dataset provenance.

## Baselines
- Logistic Regression
- Random Forest
- XGBoost
- Multi-Layer Perceptron
- Isolation Forest
- Autoencoder

## Hybrid evaluation
Compare supervised-only, anomaly-only, and hybrid approaches. Normalize component scores using training/validation information and tune combination weights without test-set access.

## Reporting
Report precision, recall, F1, PR-AUC, false-positive rate, false-negative rate, confusion matrices, calibration, and inference latency where relevant. Report class-wise results and uncertainty where possible.
