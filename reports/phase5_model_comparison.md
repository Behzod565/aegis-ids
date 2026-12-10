# Phase 5 — Systematic Model Comparison

## Evaluation protocol

- Evaluation: existing validation split only.
- Validation records: 423,558.
- Classes: 15.
- Test split accessed: **No**.
- No models were retrained for this report.

## Multiclass model comparison

| Model | Accuracy | Macro F1 | Weighted F1 | Training records |
|---|---:|---:|---:|---:|
| baseline | 0.825493 | 0.106485 | 0.796432 | 1,976,607 |
| baseline_weighted | 0.826704 | 0.115706 | 0.802988 | 1,976,607 |
| baseline_weighted_shuffled | 0.849447 | 0.176412 | 0.814701 | 1,976,607 |
| phase3_hist_gradient | 0.994107 | 0.846026 | 0.994335 | 67,732 |
| phase3_hist_gradient_seed_43 | 0.997162 | 0.830031 | 0.997402 | 67,732 |
| phase3_hist_gradient_seed_44 | 0.995812 | 0.822006 | 0.996158 | 67,732 |

## HGB seed stability

- Macro F1 mean: **0.832688**
- Population standard deviation: 0.009984
- Range: 0.822006–0.846026

## HGB per-class stability

| Class | Support | Mean F1 | Population SD |
|---|---:|---:|---:|
| BENIGN | 340854 | 0.9976 | 0.0008 |
| Bot | 295 | 0.5690 | 0.0334 |
| DDoS | 19203 | 0.9986 | 0.0001 |
| DoS GoldenEye | 1544 | 0.9763 | 0.0054 |
| DoS Hulk | 33878 | 0.9942 | 0.0009 |
| DoS Slowhttptest | 825 | 0.9581 | 0.0226 |
| DoS slowloris | 870 | 0.9858 | 0.0005 |
| FTP-Patator | 1190 | 0.9772 | 0.0308 |
| Heartbleed | 1 | 0.4444 | 0.1571 |
| Infiltration | 6 | 0.8308 | 0.0650 |
| PortScan | 23683 | 0.9891 | 0.0083 |
| SSH-Patator | 882 | 0.9615 | 0.0024 |
| Web Attack - Brute Force | 226 | 0.7303 | 0.0326 |
| Web Attack - Sql Injection | 3 | 0.6667 | 0.0000 |
| Web Attack - XSS | 98 | 0.4109 | 0.0052 |

## Interpretation and limitations

- HGB is the leading candidate among the evaluated multiclass models.
- SGD's shuffled weighted variant improved over the other SGD variants.
- This is not a data-matched comparison: SGD used the full training split, while HGB used a class-capped sample of 67,732 records.
- Heartbleed, SQL Injection, and Infiltration have validation supports of 1, 3, and 6. Their F1 values are not reliable estimates of generalization.
- HGB seed variation indicates that performance is not identical across runs.
- Phase 4 binary anomaly-detection results are deliberately excluded from this multiclass ranking.
- The untouched test split remains reserved for Phase 8.

## Phase 5 decision

**Retain HistGradientBoostingClassifier as the leading candidate.** Do not call it the final selected model yet. Continue with explainability and robustness analysis before final test evaluation.
