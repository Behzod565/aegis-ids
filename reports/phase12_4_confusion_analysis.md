# Phase 12.4 — Confusion-Pair Analysis

- Validation records: 423,558
- Accuracy: 0.994107
- Frozen model; no retraining.
- No calibration fitting.
- Test split not accessed.

## Top 30 confusion pairs

| Actual class | Predicted class | Count | Mean confidence | ≥90% confidence | ≥99% confidence |
|---|---|---:|---:|---:|---:|
| PortScan | BENIGN | 937 | 0.732451 | 148 | 7 |
| BENIGN | DoS Hulk | 404 | 0.872746 | 260 | 49 |
| BENIGN | Bot | 402 | 0.866842 | 230 | 165 |
| BENIGN | FTP-Patator | 169 | 0.409579 | 0 | 0 |
| BENIGN | DoS Slowhttptest | 115 | 0.806596 | 20 | 6 |
| BENIGN | PortScan | 71 | 0.775681 | 3 | 1 |
| BENIGN | SSH-Patator | 67 | 0.847024 | 37 | 2 |
| Web Attack - Brute Force | Web Attack - XSS | 66 | 0.663419 | 2 | 0 |
| Web Attack - XSS | Web Attack - Brute Force | 51 | 0.706109 | 8 | 0 |
| BENIGN | DDoS | 45 | 0.809227 | 21 | 7 |
| BENIGN | DoS GoldenEye | 39 | 0.765239 | 13 | 8 |
| DoS Hulk | DoS GoldenEye | 28 | 0.745950 | 2 | 0 |
| BENIGN | Web Attack - Brute Force | 22 | 0.601333 | 3 | 1 |
| BENIGN | Web Attack - XSS | 17 | 0.632131 | 1 | 0 |
| BENIGN | DoS slowloris | 17 | 0.562297 | 0 | 0 |
| DoS Hulk | BENIGN | 12 | 0.526410 | 0 | 0 |
| PortScan | DoS Hulk | 5 | 0.891564 | 3 | 1 |
| DoS Slowhttptest | DoS slowloris | 4 | 0.866179 | 3 | 1 |
| PortScan | Web Attack - XSS | 3 | 0.593978 | 0 | 0 |
| DoS Hulk | DoS Slowhttptest | 3 | 0.509994 | 0 | 0 |
| Bot | BENIGN | 2 | 0.856307 | 0 | 0 |
| DoS slowloris | BENIGN | 2 | 0.632677 | 0 | 0 |
| DoS Hulk | DDoS | 2 | 0.861464 | 0 | 0 |
| DDoS | DoS Hulk | 1 | 0.629334 | 0 | 0 |
| DDoS | BENIGN | 1 | 0.562828 | 0 | 0 |
| DDoS | DoS Slowhttptest | 1 | 0.634323 | 0 | 0 |
| PortScan | DoS slowloris | 1 | 0.438807 | 0 | 0 |
| BENIGN | Heartbleed | 1 | 0.520859 | 0 | 0 |
| BENIGN | Web Attack - Sql Injection | 1 | 0.978009 | 1 | 0 |
| Infiltration | BENIGN | 1 | 0.769153 | 0 | 0 |
