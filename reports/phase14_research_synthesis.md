# AEGIS-IDS — Phase 14 Research Synthesis

## 1. Purpose

This report consolidates the experimental findings from Phases 3–13.

The objective is to establish what AEGIS-IDS has demonstrated, identify measured weaknesses, distinguish reliable conclusions from exploratory observations, and document the limitations that must be addressed before deployment or claims of generalization.

This phase is analytical and documentary. It does not retrain, modify, or recalibrate the model.

## 2. Experimental integrity

- Primary classifier: frozen Phase 3 HistGradientBoostingClassifier.
- Input features: 77.
- Classification classes: 15.
- Dataset: CIC-IDS2017.
- Training records: 1,976,607.
- Validation records: 423,558.
- Held-out test records: 423,558.
- Existing grouped dataset assignments preserved.
- Phase 9 final test evaluation performed once.
- No additional test evaluation or test-driven model selection in this phase.

Validation experiments are distinguished from the final held-out test evaluation throughout this report.

## 3. Final held-out test performance

Phase 9 evaluated the frozen classifier on the held-out test split.

| Metric | Result |
|---|---:|
| Accuracy | 0.993755 |
| Macro precision | 0.806862 |
| Macro recall | 0.927477 |
| Macro F1 | 0.854051 |
| Weighted precision | 0.994510 |
| Weighted recall | 0.993755 |
| Weighted F1 | 0.993992 |
| Correct predictions | 420,913 |
| Incorrect predictions | 2,645 |

### 3.1 Per-class weaknesses

| Class | Test F1 |
|---|---:|
| Bot | 0.588822 |
| Web Attack - Brute Force | 0.717949 |
| Web Attack - Sql Injection | 0.571429 |
| Web Attack - XSS | 0.474138 |

The model performs strongly on several high-support classes, but its weaker web-attack and Bot results demonstrate that aggregate accuracy alone is insufficient.

Some rare classes have extremely small test supports. Their metrics should not be interpreted as precise estimates of general performance.

### 3.2 Important test-set errors

- BENIGN → Bot: 412.
- BENIGN → DoS Hulk: 477.
- BENIGN → FTP-Patator: 202.
- PortScan → BENIGN: 1,010.
- Web Attack - Brute Force → Web Attack - XSS: 58.
- Web Attack - XSS → Web Attack - Brute Force: 43.

These results identify important error categories, but the test set must remain reserved from further tuning.

## 4. Feature dependence and association

Phases 6 and 8 investigated feature importance and feature-label association.

### 4.1 Destination Port

Destination Port repeatedly appeared as a highly influential feature.

Evidence includes:

- High permutation importance in Phase 6.
- Strong mutual information with class labels in Phase 8.2.
- Statistically significant bias-adjusted association in Phase 8.3.
- Strong local sensitivity in Phase 11.
- Substantial changes in alternate-model performance when Destination Port was excluded.

The no-Destination-Port model experienced a macro F1 reduction of approximately 0.0714 compared with the original model.

This does not establish that Destination Port is invalid or that the original model has leakage. It demonstrates substantial dependence on port information within this dataset.

Dataset collection characteristics and feature-label associations require further investigation.

### 4.2 Feature association limitations

Mutual information and permutation importance measure statistical association and predictive dependence.

They do not establish causality or prove that a feature will remain useful in another network environment.

## 5. Robustness and sensitivity

### 5.1 Feature missingness

Phase 7 evaluated synthetic MCAR feature missingness.

| Missingness | Accuracy | Macro F1 |
|---|---:|---:|
| 0% | 0.994107 | 0.846026 |
| 1% | 0.991560 | 0.841109 |
| 5% | 0.980241 | 0.794097 |
| 10% | 0.963266 | 0.751357 |
| 25% | 0.900569 | 0.548940 |

Performance deteriorated as synthetic missingness increased.

This is a controlled stress test, not evidence of performance under real network telemetry failures.

### 5.2 Negative-value sensitivity

Phase 8 investigated 425 validation records containing at least one negative value in eight audited features.

| Scenario | Accuracy |
|---|---:|
| Original | 0.988235 |
| Zero replacement | 0.988235 |
| Median replacement | 0.992941 |

Only a small number of predictions changed.

The experiment does not prove that negative values are corrupted. Some may represent sentinel values or dataset-specific conventions.

### 5.3 Local perturbation sensitivity

Phase 7 also evaluated numerical perturbations and fixed-port interventions.

These experiments demonstrated that some predictions are sensitive to synthetic changes in selected features.

They do not establish real-world attack robustness or causal feature effects.

## 6. Explainability findings

### 6.1 Local feature ablation

Phase 11 evaluated 130 validation examples.

- Correct predictions: 119/130.
- Sample accuracy: 0.915385.
- Features examined: 77.
- Test split accessed: No.

The method replaced one feature at a time with its training-derived mean and measured the change in the original predicted-class probability.

These values represent local prediction sensitivity, not SHAP values, causal effects, or additive feature contributions.

### 6.2 Reference sensitivity

Phase 11.2 compared training-mean and training-median reference values.

| Measure | Result |
|---|---:|
| Mean Spearman correlation | 0.5728 |
| Median Spearman correlation | 0.5873 |
| Top-1 agreement | 0.4385 |
| Top-10 overlap | 0.5262 |
| Top-10 Jaccard | 0.3717 |

The moderate agreement demonstrates that local explanations depend materially on the reference choice.

Consequently, explanations should be presented with their methodology and limitations rather than as definitive accounts of model decisions.

## 7. Probability calibration

Phase 12 measured probability reliability on 423,558 validation records.

| Metric | Result |
|---|---:|
| Accuracy | 0.994107 |
| Mean top-label confidence | 0.991338 |
| Top-label ECE | 0.004273 |
| Multiclass Brier score | 0.010229 |
| Multiclass log loss | 0.021785 |

These aggregate metrics appear strong, but they conceal important class-specific problems.

### 7.1 Predicted-class conditional calibration

| Predicted class | Precision | Mean confidence | Conditional ECE |
|---|---:|---:|---:|
| Bot | 0.421583 | 0.921756 | 0.500173 |
| Web Attack - Brute Force | 0.683761 | 0.791924 | 0.114872 |
| Web Attack - XSS | 0.350746 | 0.671471 | 0.320724 |
| PortScan | 0.996887 | 0.906522 | 0.090400 |
| DoS Slowhttptest | 0.871277 | 0.972049 | 0.100772 |

The Bot and XSS results demonstrate that confidence is not uniformly reliable across predicted classes.

A low overall ECE does not establish reliable class-specific probabilities.

No calibration mapping was fitted. The production model must not be described as calibrated.

## 8. Error analysis and root causes

Phase 12 identified the largest validation confusion pairs:

| Actual → Predicted | Errors |
|---|---:|
| PortScan → BENIGN | 937 |
| BENIGN → DoS Hulk | 404 |
| BENIGN → Bot | 402 |
| BENIGN → FTP-Patator | 169 |
| BENIGN → DoS Slowhttptest | 115 |
| Brute Force → XSS | 66 |
| XSS → Brute Force | 51 |

Phase 13 compared feature distributions between selected misclassified and correctly classified validation examples.

It investigated five confusion pairs and 77 features per pair, producing 385 comparisons.

The corrected comparison methodology defines robust effect size as:

Median difference / pooled IQR.

When pooled IQR is zero, the effect size is undefined rather than zero.

- Comparisons: 385.
- Undefined effect sizes: 231.
- Finite effect sizes: 154.
- Correct cohort populations verified.
- Model retrained: No.
- Test split accessed: No.

These comparisons are descriptive. They identify distributional differences, not causal explanations of individual errors.

Small error cohorts, correlated features, and synthetic feature combinations limit interpretation.

## 9. Main research conclusions

The experiments support the following conclusions:

1. The frozen classifier achieves high aggregate performance on the held-out portion of CIC-IDS2017.
2. Aggregate accuracy and weighted F1 conceal meaningful weaknesses in minority classes.
3. Destination Port is strongly associated with predictions and deserves further cross-dataset investigation.
4. Synthetic feature missingness can substantially reduce performance.
5. Local feature-ablation explanations are sensitive to reference selection.
6. Aggregate calibration metrics conceal severe predicted-class confidence problems.
7. Several recurring confusion pairs account for a substantial portion of classification errors.
8. Feature distribution comparisons provide useful diagnostic evidence but do not establish causality.
9. Performance on one dataset does not establish generalization to unseen networks or future traffic.

## 10. Research limitations

### Dataset generalization

All primary experiments use CIC-IDS2017. No independent external dataset has established cross-dataset generalization.

### Class imbalance

Several classes have very low support, making their reported metrics statistically unstable.

### Feature dependence

The classifier depends substantially on selected traffic features, especially Destination Port.

### Calibration

The current model has not undergone calibration fitting. Class-specific confidence reliability remains problematic.

### Explainability

The local ablation method is sensitive to reference selection and can generate unrealistic feature combinations.

### Robustness

Synthetic perturbations and MCAR missingness do not reproduce the full complexity of real network telemetry.

### Operational validation

The experiments do not establish production readiness, real-time detection performance, operational false-positive rates, or resilience to changing network environments.

## 11. Recommended future research

The next research priorities should be:

1. Independent external-dataset evaluation.
2. Cross-dataset and cross-environment generalization.
3. Investigation of Destination Port dependence and dataset-specific shortcuts.
4. More reliable minority-class detection.
5. Class-specific confidence reliability and calibration research.
6. Realistic missing telemetry and feature-quality evaluation.
7. Better explanation methods with stability and sanity checks.
8. Operational evaluation using representative network telemetry.

External evaluation should use a separately documented protocol and must not be used to retroactively tune the already evaluated Phase 9 test results.

## 12. Final integrity statement

Phase 14 is a synthesis of existing experimental evidence.

- No model retraining.
- No model modification.
- No calibration fitting.
- No new test-set evaluation.
- No test-driven parameter selection.

The Phase 9 held-out test results remain the final reported test evaluation.

## 13. Overall assessment

AEGIS-IDS demonstrates a functioning multiclass intrusion-detection research prototype with a frozen machine-learning model, reproducible evaluation artifacts, inference API integration, robustness experiments, calibration analysis, local sensitivity analysis, and structured error investigation.

The strongest contribution is not simply its aggregate accuracy. It is the systematic investigation of where the classifier succeeds, where it fails, how its predictions depend on features, and where confidence and explanation methods are unreliable.

The next major scientific milestone is independent external validation and evidence of generalization beyond CIC-IDS2017.
