# Research Methodology — AEGIS-IDS

## 1. Research scope

This study evaluates defensive network intrusion detection using CIC-IDS2017. The completed experiments investigate supervised multiclass classification, anomaly detection, feature dependence, robustness, local prediction sensitivity, probability calibration, and classification errors.

The work is organized into research phases 3–14. External-dataset generalization and operational deployment have not yet been established.

## 2. Dataset and preprocessing

- Primary dataset: CIC-IDS2017.
- Original dataset attribution and provenance are documented in the root README.
- Dataset size after loading: 2,830,743 records.
- Model input: 77 features.
- Classification task: 15 classes.
- Duplicate and conflicting records were audited before evaluation.
- Conflicting groups were excluded according to the documented preprocessing procedure.
- Training-fitted preprocessing was used to avoid fitting transformations on validation or test records.

The dataset loader supports split-specific, chunked evaluation and preserves group assignments.

## 3. Evaluation design

The research distinguishes training, validation, and held-out test data.

- Training data is used for model fitting and fitting preprocessing transformations.
- Validation data is used for model comparison, robustness experiments, sensitivity analysis, and error investigation.
- The held-out test split was evaluated in Phase 9.
- The final test results are not used for subsequent model tuning.

Group-aware handling and duplicate auditing are used to reduce leakage risks. The experiments remain specific to the available CIC-IDS2017 dataset and split construction.

## 4. Supervised classification

The primary evaluated multiclass model is HistGradientBoosting.

Additional experiments include:
- Baseline classifier comparisons.
- Training-seed stability analysis.
- Feature permutation importance.
- Destination Port ablation and port-only diagnostic experiments.
- Class-wise performance and confusion analysis.

The selected frozen model is stored at:

`models/phase3_hist_gradient/model.joblib`

Its SHA-256 checksum is recorded alongside the model.

## 5. Anomaly detection

An Isolation Forest experiment was conducted using benign training data and a threshold calibrated using training information.

Its binary detection results are reported separately from the multiclass classifier results.

The anomaly experiment does not establish that a combined hybrid system improves performance. A validated hybrid advantage remains an open research question.

## 6. Robustness and feature analysis

Validation experiments examined:
- Numeric feature perturbations.
- Fixed Destination Port interventions.
- Synthetic MCAR feature missingness.
- Negative-value replacement sensitivity.
- Feature-label association and permutation testing.
- Performance changes after removing Destination Port.

Synthetic perturbations are controlled stress tests. They do not establish robustness to real-world telemetry failures or previously unseen environments.

## 7. Explainability and error analysis

Global feature importance was examined using permutation importance.

Local prediction sensitivity was investigated through feature ablation relative to training-derived reference values. Mean and median reference strategies were compared.

These local explanations measure changes in model predictions under feature replacement. They are not causal explanations, SHAP values, or additive feature attributions.

Error analysis compared correctly classified and misclassified validation records across selected confusion pairs. Undefined robust effect sizes were retained as undefined when the pooled interquartile range was zero.

## 8. Probability calibration

Calibration analysis examined:
- Top-label expected calibration error.
- Multiclass Brier score.
- Log loss.
- Class-wise one-vs-rest reliability.
- Predicted-class conditional confidence and precision.
- High-confidence classification errors.

Aggregate calibration metrics are interpreted alongside class-specific results because overall calibration can conceal serious errors for individual classes.

No probability recalibration was applied to the frozen production model in these experiments.

## 9. Software integration and testing

The project includes:
- FastAPI inference endpoints.
- Model information endpoint.
- Feature validation before prediction.
- React and TypeScript frontend.
- Backend automated tests.
- Frontend production build.

Software integration tests establish expected application behavior, not real-world detection effectiveness or production readiness.

## 10. Final held-out evaluation

The frozen multiclass model was evaluated once on the held-out CIC-IDS2017 test split.

| Metric | Result |
|---|---:|
| Records | 423,558 |
| Accuracy | 0.993755 |
| Macro F1 | 0.854051 |
| Weighted F1 | 0.993992 |

Class-wise results and confusion matrices are documented in `models/phase9_final_test/FINAL_TEST_REPORT.md`.

The test split must not be reused for tuning or iterative model selection.

## 11. Reproducibility

Research artifacts include:
- Experiment scripts.
- Model metadata and validation metrics.
- CSV and JSON analysis outputs.
- Markdown research reports.
- Model checksum.

Random seeds, preprocessing decisions, dataset provenance, and experiment limitations should be retained when reproducing or extending the work.

## 12. Limitations and future work

- Only CIC-IDS2017 has been used for the reported evaluation.
- Independent external-dataset validation remains outstanding.
- Temporal generalization has not been established.
- Synthetic missingness does not represent all real telemetry failures.
- Rare classes have limited support.
- Destination Port has a strong relationship with labels and may reflect dataset-specific artifacts.
- Local feature ablation is reference-dependent and not causal.
- Some classes exhibit substantial probability overconfidence.
- Operational latency, live traffic behavior, and deployment reliability require further evaluation.

The next research phase should establish a separate external-dataset evaluation protocol before conducting any external validation.
