# AEGIS-IDS Phase 8

## Class-Conditional Feature Dependence Analysis

Model: HistGradientBoostingClassifier
Evaluation: validation only
Training performed: No
Test split accessed: No
Validation records: 423,558

## Baseline performance

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BENIGN | 340854 | 0.997192 | 0.995981 | 0.996586 |
| Bot | 295 | 0.421583 | 0.993220 | 0.591919 |
| DDoS | 19203 | 0.997558 | 0.999844 | 0.998700 |
| DoS GoldenEye | 1544 | 0.957790 | 0.999352 | 0.978130 |
| DoS Hulk | 33878 | 0.988027 | 0.998672 | 0.993321 |
| DoS Slowhttptest | 825 | 0.871277 | 0.992727 | 0.928045 |
| DoS slowloris | 870 | 0.975225 | 0.995402 | 0.985210 |
| FTP-Patator | 1190 | 0.875644 | 1.000000 | 0.933699 |
| Heartbleed | 1 | 0.500000 | 1.000000 | 0.666667 |
| Infiltration | 6 | 1.000000 | 0.833333 | 0.909091 |
| PortScan | 23683 | 0.996887 | 0.960056 | 0.978125 |
| SSH-Patator | 882 | 0.929399 | 1.000000 | 0.963408 |
| Web Attack - Brute Force | 226 | 0.683761 | 0.707965 | 0.695652 |
| Web Attack - Sql Injection | 3 | 0.666667 | 0.666667 | 0.666667 |
| Web Attack - XSS | 98 | 0.350746 | 0.479592 | 0.405172 |

## Scenario-level results

| Scenario | Accuracy | Macro F1 |
|---|---:|---:|
| clean | 0.994107 | 0.846026 |
| destination_port_set_80 | 0.941847 | 0.445495 |
| destination_port_set_443 | 0.843755 | 0.303622 |
| destination_port_set_8080 | 0.794042 | 0.476487 |

## Class-conditional sensitivity

### destination_port_set_80

| Class | Support | Flip rate | Recall delta | F1 delta |
|---|---:|---:|---:|---:|
| BENIGN | 340854 | 0.064042 | -0.060366 | -0.031812 |
| Bot | 295 | 0.993220 | -0.993220 | -0.591919 |
| DDoS | 19203 | 0.000000 | 0.000000 | -0.014362 |
| DoS GoldenEye | 1544 | 0.000000 | 0.000000 | -0.065652 |
| DoS Hulk | 33878 | 0.000000 | 0.000000 | -0.074707 |
| DoS Slowhttptest | 825 | 0.000000 | 0.000000 | -0.446705 |
| DoS slowloris | 870 | 0.000000 | 0.000000 | -0.467268 |
| FTP-Patator | 1190 | 1.000000 | -1.000000 | -0.933699 |
| Heartbleed | 1 | 0.000000 | 0.000000 | -0.166667 |
| Infiltration | 6 | 0.333333 | -0.333333 | -0.609091 |
| PortScan | 23683 | 0.034666 | 0.034117 | 0.016384 |
| SSH-Patator | 882 | 1.000000 | -1.000000 | -0.963408 |
| Web Attack - Brute Force | 226 | 0.000000 | 0.000000 | -0.636415 |
| Web Attack - Sql Injection | 3 | 0.000000 | 0.000000 | -0.629283 |
| Web Attack - XSS | 98 | 0.000000 | 0.000000 | -0.393365 |

### destination_port_set_443

| Class | Support | Flip rate | Recall delta | F1 delta |
|---|---:|---:|---:|---:|
| BENIGN | 340854 | 0.003796 | 0.003790 | -0.085090 |
| Bot | 295 | 0.993220 | -0.993220 | -0.591919 |
| DDoS | 19203 | 0.989949 | -0.989845 | -0.978901 |
| DoS GoldenEye | 1544 | 0.758420 | -0.757772 | -0.588980 |
| DoS Hulk | 33878 | 0.921158 | -0.920184 | -0.847770 |
| DoS Slowhttptest | 825 | 0.260606 | -0.256970 | -0.119251 |
| DoS slowloris | 870 | 0.185057 | -0.182759 | -0.090274 |
| FTP-Patator | 1190 | 1.000000 | -1.000000 | -0.933699 |
| Heartbleed | 1 | 0.000000 | 0.000000 | 0.000000 |
| Infiltration | 6 | 0.833333 | -0.833333 | -0.909091 |
| PortScan | 23683 | 0.451252 | -0.450872 | -0.303477 |
| SSH-Patator | 882 | 1.000000 | -1.000000 | -0.963408 |
| Web Attack - Brute Force | 226 | 0.977876 | -0.685841 | -0.652362 |
| Web Attack - Sql Injection | 3 | 1.000000 | -0.666667 | -0.666667 |
| Web Attack - XSS | 98 | 1.000000 | -0.479592 | -0.405172 |

### destination_port_set_8080

| Class | Support | Flip rate | Recall delta | F1 delta |
|---|---:|---:|---:|---:|
| BENIGN | 340854 | 0.129073 | -0.124185 | -0.086118 |
| Bot | 295 | 0.003390 | 0.003390 | -0.583829 |
| DDoS | 19203 | 0.945842 | -0.945738 | -0.896042 |
| DoS GoldenEye | 1544 | 0.002591 | -0.001943 | 0.009050 |
| DoS Hulk | 33878 | 0.651131 | -0.650599 | -0.476920 |
| DoS Slowhttptest | 825 | 0.132121 | -0.128485 | -0.056940 |
| DoS slowloris | 870 | 0.006897 | -0.002299 | 0.009036 |
| FTP-Patator | 1190 | 1.000000 | -1.000000 | -0.933699 |
| Heartbleed | 1 | 0.000000 | 0.000000 | 0.000000 |
| Infiltration | 6 | 1.000000 | -0.833333 | -0.909091 |
| PortScan | 23683 | 0.008445 | 0.006038 | 0.000008 |
| SSH-Patator | 882 | 1.000000 | -1.000000 | -0.963408 |
| Web Attack - Brute Force | 226 | 0.747788 | -0.606195 | -0.513112 |
| Web Attack - Sql Injection | 3 | 0.000000 | 0.000000 | 0.000000 |
| Web Attack - XSS | 98 | 0.795918 | -0.275510 | -0.142015 |

## Methodological limitations

- Port substitutions are synthetic interventions.
- They do not represent realistic traffic transformations.
- Port distributions describe the validation dataset, not all networks.
- Feature dependence does not independently establish data leakage.
- No model training or test-set evaluation was performed.
