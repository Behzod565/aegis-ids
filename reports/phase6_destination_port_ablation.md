# Phase 6 — Destination Port Ablation

**Evaluation:** complete validation split
**Test split accessed:** No

| Metric | Original (77 features) | Ablated (76 features) | Delta |
|---|---:|---:|---:|
| accuracy | 0.994107 | 0.995162 | +0.001055 |
| macro_f1 | 0.846026 | 0.774658 | -0.071368 |
| weighted_f1 | 0.994335 | 0.995645 | +0.001310 |

## Methodology

- Destination Port was excluded from training and validation.
- Preprocessing was fitted on training records only.
- The deterministic stratified sampling procedure was reproduced.
- The original class-weight formula and HGB hyperparameters were retained.
- Evaluation used all validation records and the original 15-class order.
- The test split was not accessed.

## Per-class validation metrics

| Class | Original F1 | Ablated F1 | Delta | Support |
|---|---:|---:|---:|---:|
| BENIGN | 0.9966 | 0.9972 | +0.0006 | 340,854 |
| Bot | 0.5919 | 0.4903 | -0.1016 | 295 |
| DDoS | 0.9987 | 0.9984 | -0.0003 | 19,203 |
| DoS GoldenEye | 0.9781 | 0.9677 | -0.0104 | 1,544 |
| DoS Hulk | 0.9933 | 0.9918 | -0.0015 | 33,878 |
| DoS Slowhttptest | 0.9280 | 0.9150 | -0.0131 | 825 |
| DoS slowloris | 0.9852 | 0.9791 | -0.0061 | 870 |
| FTP-Patator | 0.9337 | 0.9387 | +0.0050 | 1,190 |
| Heartbleed | 0.6667 | 0.5000 | -0.1667 | 1 |
| Infiltration | 0.9091 | 0.1905 | -0.7186 | 6 |
| PortScan | 0.9781 | 0.9971 | +0.0189 | 23,683 |
| SSH-Patator | 0.9634 | 0.9866 | +0.0232 | 882 |
| Web Attack - Brute Force | 0.6957 | 0.6453 | -0.0504 | 226 |
| Web Attack - Sql Injection | 0.6667 | 0.6667 | +0.0000 | 3 |
| Web Attack - XSS | 0.4052 | 0.3556 | -0.0496 | 98 |
