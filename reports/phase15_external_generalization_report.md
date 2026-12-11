# Phase 15 — External Dataset Generalization

## 1. Research question

Does the frozen CIC-IDS2017-trained AEGIS-IDS model generalize to an independently collected CSE-CIC-IDS2018 sample?

This experiment uses the March 1, 2018 sample only. It is not a full-dataset evaluation.

## 2. Experimental controls

- Frozen Phase 3 HistGradientBoosting model.
- No retraining or fine-tuning.
- No threshold adjustment.
- No Phase 9 held-out test access.
- 77 external features mapped to the model's 77 expected feature positions.
- Binary evaluation: Benign = 0; Infilteration = 1.
- Any non-BENIGN model prediction is counted as ATTACK.

## 3. External evaluation

| Metric | Result |
|---|---:|
| External records | 331,100 |
| Benign records | 238,037 |
| Attack records | 93,063 |
| Accuracy | 0.715657 |
| Balanced accuracy | 0.499724 |
| Attack precision | 0.265076 |
| Attack recall | 0.006565 |
| Attack F1 | 0.012814 |
| Specificity | 0.992883 |
| False positive rate | 0.007117 |

Confusion matrix:

| | Predicted benign | Predicted attack |
|---|---:|---:|
| Actual benign | 236,343 | 1,694 |
| Actual attack | 92,452 | 611 |

The model detected only 611 of 93,063 external attacks. Accuracy is misleading under this class distribution. Balanced accuracy is approximately 0.5.

## 4. Feature distribution audit

All 77 model features were audited. No feature was missing.

### Largest p95 distribution shifts

| feature                 |     train_p95 |   external_p95 |   p95_shift_sd |
|:------------------------|--------------:|---------------:|---------------:|
| RST Flag Count          |        0.0000 |         1.0000 |        66.0634 |
| ECE Flag Count          |        0.0000 |         1.0000 |        65.9181 |
| Init_Win_bytes_backward |    14472.0000 |     62868.0000 |         5.7104 |
| Fwd PSH Flags           |        0.0000 |         1.0000 |         4.7528 |
| SYN Flag Count          |        0.0000 |         1.0000 |         4.7528 |
| Bwd Packets/s           |    23809.5238 |    200000.0000 |         4.5943 |
| Fwd IAT Std             | 31500000.0000 |   7176512.9267 |        -2.5850 |
| Bwd Packet Length Mean  |     1932.5000 |       400.8462 |        -2.5657 |
| Avg Bwd Segment Size    |     1932.5000 |       400.8462 |        -2.5657 |
| Bwd Packet Length Max   |     5792.0000 |      1460.0000 |        -2.2588 |
| Packet Length Mean      |      916.3846 |       243.5385 |        -2.2254 |
| Flow IAT Std            | 24500000.0000 |   7061296.5191 |        -2.2008 |
| Average Packet Size     |      972.4167 |       255.9269 |        -2.1813 |
| Max Packet Length       |     5792.0000 |      1460.0000 |        -2.1638 |
| Packet Length Std       |     1746.9219 |       457.5003 |        -2.0655 |

### Largest p99 distribution shifts

| feature                |     train_p99 |   external_p99 |   p99_shift_sd |
|:-----------------------|--------------:|---------------:|---------------:|
| RST Flag Count         |        0.0000 |         1.0000 |        66.0634 |
| ECE Flag Count         |        0.0000 |         1.0000 |        65.9181 |
| Flow IAT Min           |   565942.1400 |  86100000.0000 |        28.8066 |
| Flow IAT Mean          | 21400000.0000 |  86100000.0000 |        14.3639 |
| Bwd Packets/s          |    71428.5714 |    500000.0000 |        11.1752 |
| FIN Flag Count         |        1.0000 |         0.0000 |        -5.6282 |
| Bwd IAT Min            | 48900000.0000 |   3204691.8700 |        -5.5017 |
| Packet Length Variance |  8527849.5280 |    411917.6647 |        -4.9699 |
| Bwd IAT Mean           | 53900000.0000 |  11800000.0000 |        -4.7443 |
| Active Min             |  1485266.9400 |   4000314.0000 |         4.3469 |
| Max Packet Length      |    10135.0000 |      1460.0000 |        -4.3331 |
| Avg Fwd Segment Size   |     1035.5000 |       262.6667 |        -4.1560 |
| Fwd Packet Length Mean |     1035.5000 |       262.6667 |        -4.1560 |
| Bwd Packet Length Std  |     4128.3193 |       695.7694 |        -4.1458 |
| Fwd IAT Min            | 52300000.0000 |  86100000.0000 |         3.9334 |

Median shifts alone understate distribution differences. Several features show substantial tail shifts, particularly packet-length statistics, packet rates, and backward-direction statistics.

The audit measures marginal distribution differences. It does not establish that any individual feature caused the model's errors.

## 5. Feature ablation experiments

### RST and ECE flags

Replacing both features with their training means changed zero predictions.

Conclusion: their large prevalence shift did not explain the observed external failure in this sample.

### Destination Port

Replacing Destination Port with its training mean changed 2,787 predictions (0.841740%).

| Metric | Original | Port ablated |
|---|---:|---:|
| Accuracy | 0.715657 | 0.719000 |
| Balanced accuracy | 0.499724 | 0.501134 |
| Attack precision | 0.265076 | 0.518809 |
| Attack recall | 0.006565 | 0.003557 |
| Attack F1 | 0.012814 | 0.007065 |

Port ablation reduced false positives but also reduced true positives. Attack F1 worsened. This does not solve the generalization failure.

Mean replacement is an artificial sensitivity experiment, not a realistic deployment condition.

## 6. Interpretation

The frozen model demonstrates very poor binary attack detection on this external sample despite strong CIC-IDS2017 held-out performance.

The feature audit identifies substantial tail-distribution differences that are not visible from median comparisons alone.

The experiments do not establish a single root cause. Potential explanations include differences in traffic populations, collection conditions, flow extraction, feature semantics, and dataset construction. These remain hypotheses requiring further investigation.

## 7. Limitations

- Only one 103 MB sample from CSE-CIC-IDS2018 was evaluated.
- Results must not be generalized to the entire CSE-CIC-IDS2018 dataset.
- Binary label mapping does not evaluate 15-class external classification.
- Feature distribution comparisons do not establish causal relationships.
- Mean-replacement ablations are not equivalent to removing features during real inference.
- Cross-dataset feature compatibility is not fully established merely by matching column names and order.

## 8. Conclusion

The Phase 3 model does not demonstrate reliable external generalization on the evaluated CSE-CIC-IDS2018 sample.

The result is important negative evidence. It should be reported transparently rather than hidden through retraining, threshold changes, or selective metrics.

No model modifications were made during these experiments.

## 9. Reproducibility artifact

Feature-level distribution audit:

`reports/phase15_feature_distribution_shift.csv`
