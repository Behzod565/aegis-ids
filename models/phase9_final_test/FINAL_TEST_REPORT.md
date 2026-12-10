# AEGIS-IDS — Phase 9 Final Test Evaluation

## Evaluation protocol

- Frozen Phase 3 model.
- Existing fitted preprocessor.
- Untouched test split.
- No retraining or parameter tuning.
- Streaming evaluation.

## Overall metrics

- Test records: 423,558
- Correct predictions: 420,913
- Incorrect predictions: 2,645
- Accuracy: 0.993755
- Macro precision: 0.806862
- Macro recall: 0.927477
- Macro F1: 0.854051
- Weighted precision: 0.994510
- Weighted recall: 0.993755
- Weighted F1: 0.993992

## Per-class performance

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BENIGN | 340,854 | 0.996992 | 0.995717 | 0.996354 |
| Bot | 295 | 0.417256 | 1.000000 | 0.588822 |
| DDoS | 19,203 | 0.998284 | 0.999896 | 0.999089 |
| DoS GoldenEye | 1,544 | 0.960174 | 0.999352 | 0.979372 |
| DoS Hulk | 33,877 | 0.985893 | 0.998465 | 0.992139 |
| DoS Slowhttptest | 825 | 0.877137 | 0.995152 | 0.932425 |
| DoS slowloris | 869 | 0.982955 | 0.995397 | 0.989137 |
| FTP-Patator | 1,191 | 0.854989 | 1.000000 | 0.921827 |
| Heartbleed | 2 | 0.666667 | 1.000000 | 0.800000 |
| Infiltration | 5 | 0.833333 | 1.000000 | 0.909091 |
| PortScan | 23,681 | 0.996921 | 0.956927 | 0.976515 |
| SSH-Patator | 885 | 0.927673 | 1.000000 | 0.962480 |
| Web Attack - Brute Force | 226 | 0.694215 | 0.743363 | 0.717949 |
| Web Attack - Sql Injection | 3 | 0.500000 | 0.666667 | 0.571429 |
| Web Attack - XSS | 98 | 0.410448 | 0.561224 | 0.474138 |

## Confusion matrix

Rows represent actual classes; columns represent predicted classes.

| Actual / Predicted | BENIGN | Bot | DDoS | DoS GoldenEye | DoS Hulk | DoS Slowhttptest | DoS slowloris | FTP-Patator | Heartbleed | Infiltration | PortScan | SSH-Patator | Web Attack - Brute Force | Web Attack - Sql Injection | Web Attack - XSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BENIGN | 339,394 | 412 | 33 | 37 | 477 | 102 | 9 | 202 | 1 | 1 | 70 | 69 | 27 | 1 | 19 |
| Bot | 0 | 295 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DDoS | 2 | 0 | 19,201 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DoS GoldenEye | 0 | 0 | 0 | 1,543 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DoS Hulk | 11 | 0 | 0 | 27 | 33,825 | 11 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DoS Slowhttptest | 0 | 0 | 0 | 0 | 0 | 821 | 3 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| DoS slowloris | 1 | 0 | 0 | 0 | 0 | 2 | 865 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| FTP-Patator | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1,191 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Heartbleed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Infiltration | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| PortScan | 1,010 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 22,661 | 0 | 2 | 0 | 2 |
| SSH-Patator | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 885 | 0 | 0 | 0 |
| Web Attack - Brute Force | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 168 | 0 | 58 |
| Web Attack - Sql Injection | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0 |
| Web Attack - XSS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 43 | 0 | 55 |

## Integrity

- Model retrained: No.
- Model modified: No.
- Test data modified: No.
- Validation tuning performed: No.
- Test evaluation performed once by this script.

## Limitations

These metrics estimate performance on the held-out portion of this dataset. They do not establish performance on different datasets, networks, environments, or future traffic.
