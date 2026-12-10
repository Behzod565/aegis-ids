# AEGIS-IDS Phase 4 — Anomaly Detection and Hybrid IDS

## Experimental protocol

- Isolation Forest fitted using BENIGN training records only.
- Threshold calibrated on a separate BENIGN training subset.
- Existing Phase 3 seed-42 model used as supervised reference.
- Hybrid flags supervised attacks OR anomalous records.
- Evaluation performed on the existing validation split.
- Test split accessed: No.

## Validation results

| Metric | Supervised | Isolation Forest | Hybrid |
|---|---:|---:|---:|
| accuracy | 0.994508 | 0.815156 | 0.986977 |
| precision | 0.983517 | 0.704373 | 0.947166 |
| recall | 0.988441 | 0.091930 | 0.988441 |
| f1 | 0.985973 | 0.162634 | 0.967363 |
| macro_f1 | 0.991279 | 0.529373 | 0.979614 |
| false_positive_rate | 0.004019 | 0.009362 | 0.013378 |

## Anomaly ranking metrics

- ROC AUC: 0.750917
- Average precision: 0.482342

## Calibration

- Training-only BENIGN calibration quantile: 0.99
- Anomaly threshold: 0.64807594
- Detector fitting records: 40,000
- Calibration records: 10,000

## Limitations

- CIC-IDS2017 is a public benchmark, not live network traffic.
- Binary attack detection does not identify the attack family.
- The hybrid OR rule can increase false positives.
- A training BENIGN quantile does not guarantee the same false-positive rate on validation or future traffic.
- The results do not establish detection of genuinely novel attacks.
- The test split remains untouched.
