# AEGIS-IDS Phase 7 — Feature Missingness Robustness

**Model:** Frozen Phase 3 HistGradientBoostingClassifier
**Evaluation:** Validation split only
**Training performed:** No
**Test split accessed:** No

## Methodology

- The original 77-feature model and fitted preprocessor were reused.
- Random cell-level missingness was introduced independently.
- Missing values were handled by the existing training-mean imputer.
- Each scenario used a fixed random seed for reproducibility.
- All scenarios used the same validation records and row order.
- These are synthetic MCAR stress tests, not measured real-world packet loss.

## Results

| Scenario | Accuracy | Macro F1 | Weighted F1 | Prediction flips |
|---|---:|---:|---:|---:|
| clean | 0.994107 | 0.846026 | 0.994335 | — |
| missing_1pct | 0.991560 | 0.841109 | 0.991770 | 0.2963% |
| missing_5pct | 0.980241 | 0.794097 | 0.980137 | 1.5762% |
| missing_10pct | 0.963266 | 0.751357 | 0.962003 | 3.3920% |
| missing_25pct | 0.900569 | 0.548940 | 0.887813 | 9.8610% |

## Per-class F1

| Class | Clean F1 | 1% | 5% | 10% | 25% |
|---|---:|---:|---:|---:|---:|
| BENIGN | 0.9966 | 0.9950 | 0.9883 | 0.9785 | 0.9438 |
| Bot | 0.5919 | 0.5813 | 0.5287 | 0.4669 | 0.3138 |
| DDoS | 0.9987 | 0.9959 | 0.9809 | 0.9488 | 0.7507 |
| DoS GoldenEye | 0.9781 | 0.9763 | 0.9551 | 0.8835 | 0.5163 |
| DoS Hulk | 0.9933 | 0.9890 | 0.9673 | 0.9272 | 0.7003 |
| DoS Slowhttptest | 0.9280 | 0.9274 | 0.9170 | 0.8687 | 0.5865 |
| DoS slowloris | 0.9852 | 0.9785 | 0.9489 | 0.8845 | 0.6000 |
| FTP-Patator | 0.9337 | 0.9391 | 0.9396 | 0.9113 | 0.7723 |
| Heartbleed | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 1.0000 |
| Infiltration | 0.9091 | 0.9091 | 0.5556 | 0.4545 | 0.1905 |
| PortScan | 0.9781 | 0.9638 | 0.9009 | 0.8130 | 0.5325 |
| SSH-Patator | 0.9634 | 0.9544 | 0.9391 | 0.9103 | 0.7438 |
| Web Attack - Brute Force | 0.6957 | 0.6960 | 0.6518 | 0.6341 | 0.3989 |
| Web Attack - Sql Injection | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.0000 |
| Web Attack - XSS | 0.4052 | 0.3775 | 0.3050 | 0.2555 | 0.1846 |

## Interpretation limits

- MCAR assumes each feature cell has an independent missingness chance.
- Real telemetry failures may be correlated or feature-specific.
- Results measure sensitivity to this defined corruption process only.
- No claim of production robustness or out-of-distribution generalization is made.
- Rare-class scores must be interpreted alongside their validation supports.

Clean metrics reproduce Phase 3 within tolerance: **True**

Elapsed time: 1175.9 seconds
