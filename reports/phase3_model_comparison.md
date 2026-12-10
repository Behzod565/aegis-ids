# AEGIS-IDS — Phase 3 Model Comparison

**Evaluation:** validation split only
**Test split accessed:** No

| Rank | Model | Accuracy | Macro F1 | Weighted F1 |
|---:|---|---:|---:|---:|
| 1 | HistGradientBoosting | 0.994107 | 0.846026 | 0.994335 |
| 2 | SGD weighted shuffled | 0.849447 | 0.176412 | 0.814701 |
| 3 | SGD weighted | 0.826704 | 0.115706 | 0.802988 |
| 4 | SGD unweighted | 0.825493 | 0.106485 | 0.796432 |

## Methodology

- Existing group-aware split assignments were preserved.
- Preprocessing statistics were fitted on training records only.
- The nonlinear model used deterministic per-class reservoir sampling.
- Model comparison used validation macro F1.
- The test split was not accessed.
- Results are preliminary and require further robustness analysis.

## Per-class validation metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| BENIGN | 0.9972 | 0.9960 | 0.9966 | 340,854 |
| Bot | 0.4216 | 0.9932 | 0.5919 | 295 |
| DDoS | 0.9976 | 0.9998 | 0.9987 | 19,203 |
| DoS GoldenEye | 0.9578 | 0.9994 | 0.9781 | 1,544 |
| DoS Hulk | 0.9880 | 0.9987 | 0.9933 | 33,878 |
| DoS Slowhttptest | 0.8713 | 0.9927 | 0.9280 | 825 |
| DoS slowloris | 0.9752 | 0.9954 | 0.9852 | 870 |
| FTP-Patator | 0.8756 | 1.0000 | 0.9337 | 1,190 |
| Heartbleed | 0.5000 | 1.0000 | 0.6667 | 1 |
| Infiltration | 1.0000 | 0.8333 | 0.9091 | 6 |
| PortScan | 0.9969 | 0.9601 | 0.9781 | 23,683 |
| SSH-Patator | 0.9294 | 1.0000 | 0.9634 | 882 |
| Web Attack - Brute Force | 0.6838 | 0.7080 | 0.6957 | 226 |
| Web Attack - Sql Injection | 0.6667 | 0.6667 | 0.6667 | 3 |
| Web Attack - XSS | 0.3507 | 0.4796 | 0.4052 | 98 |
