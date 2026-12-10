# Phase 12.2 — Predicted-Class Calibration

- Validation records: 423,558
- Accuracy: 0.994107
- Frozen model; no calibration fitting or retraining.
- Test split not accessed.

| Predicted class | Count | Precision | Mean confidence | Conditional ECE | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| BENIGN | 340440 | 0.997192 | 0.996735 | 0.001933 | 956 | 1370 |
| Bot | 695 | 0.421583 | 0.921756 | 0.500173 | 402 | 2 |
| DDoS | 19247 | 0.997558 | 0.999352 | 0.001794 | 47 | 3 |
| DoS GoldenEye | 1611 | 0.957790 | 0.989285 | 0.031495 | 68 | 1 |
| DoS Hulk | 34243 | 0.988027 | 0.997070 | 0.009189 | 410 | 45 |
| DoS Slowhttptest | 940 | 0.871277 | 0.972049 | 0.100772 | 121 | 6 |
| DoS slowloris | 888 | 0.975225 | 0.987862 | 0.012983 | 22 | 4 |
| FTP-Patator | 1359 | 0.875644 | 0.926464 | 0.051047 | 169 | 0 |
| Heartbleed | 2 | 0.500000 | 0.752986 | 0.267873 | 1 | 0 |
| Infiltration | 5 | 1.000000 | 0.977029 | 0.022971 | 0 | 1 |
| PortScan | 22808 | 0.996887 | 0.906522 | 0.090400 | 71 | 946 |
| SSH-Patator | 949 | 0.929399 | 0.988908 | 0.059509 | 67 | 0 |
| Web Attack - Brute Force | 234 | 0.683761 | 0.791924 | 0.114872 | 74 | 66 |
| Web Attack - Sql Injection | 3 | 0.666667 | 0.976967 | 0.310301 | 1 | 1 |
| Web Attack - XSS | 134 | 0.350746 | 0.671471 | 0.320724 | 87 | 51 |
