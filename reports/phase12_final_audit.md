# AEGIS-IDS Phase 12 Final Audit

- Generated: 2026-12-10T07:30:06.859491+00:00
- Status: **PASS**
- Checks passed: 91/91
- Checks failed: 0
- Model modified: No
- Retraining: No
- Calibrator fitted: No
- Test split accessed: No

| Check | Result | Detail |
|---|---|---|
| Baseline artifact exists | PASS | models/phase12_calibration_baseline/calibration_results.json |
| Baseline test split untouched | PASS |  |
| Baseline no retraining | PASS |  |
| Baseline no calibrator | PASS |  |
| Baseline frozen model | PASS |  |
| Predicted-class calibration artifact exists | PASS | models/phase12_2_predicted_class_calibration/predicted_class_calibration.json |
| Predicted-class calibration test split untouched | PASS |  |
| Predicted-class calibration no retraining | PASS |  |
| Predicted-class calibration no calibrator | PASS |  |
| Predicted-class calibration frozen model | PASS |  |
| Confusion analysis artifact exists | PASS | models/phase12_4_confusion_analysis/confusion_analysis.json |
| Confusion analysis test split untouched | PASS |  |
| Confusion analysis no retraining | PASS |  |
| Confusion analysis no calibrator | PASS |  |
| Confusion analysis frozen model | PASS |  |
| Baseline record count | PASS |  |
| Baseline top_label_ece | PASS | 0.004273245086525159 |
| Baseline multiclass_brier_score | PASS | 0.010228951461613178 |
| Baseline multiclass_log_loss | PASS | 0.021784983575344086 |
| 15 classes | PASS | 15 |
| Class result coverage | PASS |  |
| Validation record count | PASS |  |
| BENIGN counts valid | PASS |  |
| BENIGN precision | PASS |  |
| BENIGN confidence | PASS |  |
| BENIGN conditional ECE | PASS |  |
| Bot counts valid | PASS |  |
| Bot precision | PASS |  |
| Bot confidence | PASS |  |
| Bot conditional ECE | PASS |  |
| DDoS counts valid | PASS |  |
| DDoS precision | PASS |  |
| DDoS confidence | PASS |  |
| DDoS conditional ECE | PASS |  |
| DoS GoldenEye counts valid | PASS |  |
| DoS GoldenEye precision | PASS |  |
| DoS GoldenEye confidence | PASS |  |
| DoS GoldenEye conditional ECE | PASS |  |
| DoS Hulk counts valid | PASS |  |
| DoS Hulk precision | PASS |  |
| DoS Hulk confidence | PASS |  |
| DoS Hulk conditional ECE | PASS |  |
| DoS Slowhttptest counts valid | PASS |  |
| DoS Slowhttptest precision | PASS |  |
| DoS Slowhttptest confidence | PASS |  |
| DoS Slowhttptest conditional ECE | PASS |  |
| DoS slowloris counts valid | PASS |  |
| DoS slowloris precision | PASS |  |
| DoS slowloris confidence | PASS |  |
| DoS slowloris conditional ECE | PASS |  |
| FTP-Patator counts valid | PASS |  |
| FTP-Patator precision | PASS |  |
| FTP-Patator confidence | PASS |  |
| FTP-Patator conditional ECE | PASS |  |
| Heartbleed counts valid | PASS |  |
| Heartbleed precision | PASS |  |
| Heartbleed confidence | PASS |  |
| Heartbleed conditional ECE | PASS |  |
| Infiltration counts valid | PASS |  |
| Infiltration precision | PASS |  |
| Infiltration confidence | PASS |  |
| Infiltration conditional ECE | PASS |  |
| PortScan counts valid | PASS |  |
| PortScan precision | PASS |  |
| PortScan confidence | PASS |  |
| PortScan conditional ECE | PASS |  |
| SSH-Patator counts valid | PASS |  |
| SSH-Patator precision | PASS |  |
| SSH-Patator confidence | PASS |  |
| SSH-Patator conditional ECE | PASS |  |
| Web Attack - Brute Force counts valid | PASS |  |
| Web Attack - Brute Force precision | PASS |  |
| Web Attack - Brute Force confidence | PASS |  |
| Web Attack - Brute Force conditional ECE | PASS |  |
| Web Attack - Sql Injection counts valid | PASS |  |
| Web Attack - Sql Injection precision | PASS |  |
| Web Attack - Sql Injection confidence | PASS |  |
| Web Attack - Sql Injection conditional ECE | PASS |  |
| Web Attack - XSS counts valid | PASS |  |
| Web Attack - XSS precision | PASS |  |
| Web Attack - XSS confidence | PASS |  |
| Web Attack - XSS conditional ECE | PASS |  |
| Predictions sum to validation size | PASS | 423558 |
| Total FP equals total FN | PASS | FP=2496, FN=2496 |
| Accuracy consistency | PASS |  |
| Confusion validation record count | PASS | 423558 |
| Confusion accuracy | PASS | 0.994107064439817 |
| Frozen Phase 3 model exists | PASS |  |
| Baseline report exists | PASS | reports/phase12_calibration_baseline.md |
| Phase 12.2 report exists | PASS | reports/phase12_2_predicted_class_calibration.md |
| Phase 12.4 report exists | PASS | reports/phase12_4_confusion_analysis.md |

## Errors

- None

## Predicted-class results

| Class | Predictions | Precision | Mean confidence | FP | FN |
|---|---:|---:|---:|---:|---:|
| BENIGN | 340440 | 0.997192 | 0.996735 | 956 | 1370 |
| Bot | 695 | 0.421583 | 0.921756 | 402 | 2 |
| DDoS | 19247 | 0.997558 | 0.999352 | 47 | 3 |
| DoS GoldenEye | 1611 | 0.957790 | 0.989285 | 68 | 1 |
| DoS Hulk | 34243 | 0.988027 | 0.997070 | 410 | 45 |
| DoS Slowhttptest | 940 | 0.871277 | 0.972049 | 121 | 6 |
| DoS slowloris | 888 | 0.975225 | 0.987862 | 22 | 4 |
| FTP-Patator | 1359 | 0.875644 | 0.926464 | 169 | 0 |
| Heartbleed | 2 | 0.500000 | 0.752986 | 1 | 0 |
| Infiltration | 5 | 1.000000 | 0.977029 | 0 | 1 |
| PortScan | 22808 | 0.996887 | 0.906522 | 71 | 946 |
| SSH-Patator | 949 | 0.929399 | 0.988908 | 67 | 0 |
| Web Attack - Brute Force | 234 | 0.683761 | 0.791924 | 74 | 66 |
| Web Attack - Sql Injection | 3 | 0.666667 | 0.976967 | 1 | 1 |
| Web Attack - XSS | 134 | 0.350746 | 0.671471 | 87 | 51 |
