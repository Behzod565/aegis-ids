# Phase 12 — Calibration Baseline

## Protocol

- Frozen Phase 3 HistGradientBoostingClassifier.
- Full existing validation split.
- Existing grouped train/validation/test assignments preserved.
- No model retraining or calibration fitting.
- Test split not accessed.

## Overall results

- Records: 423,558
- Accuracy: 0.994107
- Mean top-label confidence: 0.991338
- Top-label ECE (15 bins): 0.004273
- Multiclass Brier score: 0.010229
- Multiclass log loss: 0.021785
- Mean classwise OVR ECE: 0.001145
- Mean classwise OVR Brier: 0.000682

## Per-class calibration

| Class | Support | OVR ECE | OVR Brier |
|---|---:|---:|---:|
| BENIGN | 340854 | 0.005880 | 0.004908 |
| Bot | 295 | 0.001359 | 0.000831 |
| DDoS | 19203 | 0.000273 | 0.000096 |
| DoS GoldenEye | 1544 | 0.000357 | 0.000120 |
| DoS Hulk | 33878 | 0.001024 | 0.000880 |
| DoS Slowhttptest | 825 | 0.000456 | 0.000225 |
| DoS slowloris | 870 | 0.000263 | 0.000044 |
| FTP-Patator | 1190 | 0.000229 | 0.000071 |
| Heartbleed | 1 | 0.000008 | 0.000001 |
| Infiltration | 6 | 0.000036 | 0.000003 |
| PortScan | 23683 | 0.006415 | 0.002514 |
| SSH-Patator | 882 | 0.000270 | 0.000131 |
| Web Attack - Brute Force | 226 | 0.000284 | 0.000198 |
| Web Attack - Sql Injection | 3 | 0.000023 | 0.000005 |
| Web Attack - XSS | 98 | 0.000301 | 0.000200 |

## Top-label reliability

| Confidence bin | Records | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.13–0.20 | 1 | 0.198819 | 0.000000 |
| 0.27–0.33 | 2 | 0.296930 | 0.000000 |
| 0.33–0.40 | 11 | 0.374448 | 0.090909 |
| 0.40–0.47 | 196 | 0.411619 | 0.066327 |
| 0.47–0.53 | 278 | 0.510787 | 0.568345 |
| 0.53–0.60 | 493 | 0.572750 | 0.653144 |
| 0.60–0.67 | 865 | 0.638669 | 0.589595 |
| 0.67–0.73 | 1411 | 0.702125 | 0.867470 |
| 0.73–0.80 | 3365 | 0.776647 | 0.895691 |
| 0.80–0.87 | 6303 | 0.832640 | 0.959860 |
| 0.87–0.93 | 2396 | 0.897037 | 0.853923 |
| 0.93–1.00 | 408237 | 0.998991 | 0.998743 |

## Limitations

- ECE depends on binning choices.
- Rare-class estimates may be unstable.
- No calibration mapping was fitted.
- This experiment does not establish performance on unseen datasets.
- Validation was used for measurement, not model selection.

## Integrity

- Model retrained: No
- Calibrator fitted: No
- Test split accessed: No
