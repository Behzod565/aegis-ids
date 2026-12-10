# AEGIS-IDS Phase 6 — Permutation Feature Importance

**Model:** HistGradientBoostingClassifier
**Evaluation:** Validation split only
**Metric:** Macro F1
**Test split accessed:** No

## Experimental design

- Sample cap: 1000 records per class.
- Minimum validation support: 30.
- Evaluated classes: 12.
- Excluded low-support classes: Heartbleed, Infiltration, Web Attack - Sql Injection.
- Permutation repetitions: 5.
- Random seed: 42.
- Sample size: 9,196.
- Sample baseline macro F1: 0.925814.

## Feature ranking

| Rank | Feature | Mean F1 decrease | Std. deviation |
|---:|---|---:|---:|
| 1 | Destination Port | 0.332461 | 0.001400 |
| 2 | min_seg_size_forward | 0.079965 | 0.002665 |
| 3 | Init_Win_bytes_forward | 0.042801 | 0.002342 |
| 4 | Bwd Packet Length Min | 0.036096 | 0.000864 |
| 5 | Fwd IAT Min | 0.032829 | 0.001449 |
| 6 | Bwd Packets/s | 0.025898 | 0.000967 |
| 7 | Total Length of Fwd Packets | 0.024495 | 0.001496 |
| 8 | Init_Win_bytes_backward | 0.021933 | 0.004643 |
| 9 | Flow Bytes/s | 0.018924 | 0.002609 |
| 10 | PSH Flag Count | 0.016629 | 0.001031 |
| 11 | Flow IAT Min | 0.014252 | 0.003390 |
| 12 | Flow Duration | 0.007801 | 0.002229 |
| 13 | Fwd IAT Max | 0.007078 | 0.002171 |
| 14 | Flow IAT Max | 0.006545 | 0.003367 |
| 15 | Fwd Packet Length Mean | 0.005933 | 0.000740 |
| 16 | Fwd IAT Std | 0.005859 | 0.002962 |
| 17 | Total Backward Packets | 0.005798 | 0.000113 |
| 18 | Total Fwd Packets | 0.004609 | 0.001029 |
| 19 | Flow IAT Mean | 0.003180 | 0.001049 |
| 20 | Fwd Header Length | 0.002610 | 0.000326 |
| 21 | URG Flag Count | 0.001626 | 0.000164 |
| 22 | act_data_pkt_fwd | 0.001574 | 0.000244 |
| 23 | Fwd Packet Length Max | 0.001484 | 0.000115 |
| 24 | Fwd Packet Length Std | 0.001244 | 0.000593 |
| 25 | Packet Length Std | 0.000909 | 0.000213 |
| 26 | Bwd Packet Length Mean | 0.000626 | 0.000127 |
| 27 | Average Packet Size | 0.000531 | 0.000991 |
| 28 | Total Length of Bwd Packets | 0.000507 | 0.000301 |
| 29 | Down/Up Ratio | 0.000220 | 0.000148 |
| 30 | Bwd Header Length | 0.000158 | 0.000132 |
| 31 | FIN Flag Count | 0.000081 | 0.000000 |
| 32 | Min Packet Length | 0.000065 | 0.000061 |
| 33 | Active Min | 0.000056 | 0.000113 |
| 34 | Bwd Packet Length Std | 0.000052 | 0.000077 |
| 35 | Bwd IAT Total | 0.000042 | 0.000053 |
| 36 | Active Std | 0.000033 | 0.000040 |
| 37 | Bwd IAT Max | 0.000027 | 0.000053 |
| 38 | Fwd Packet Length Min | 0.000008 | 0.000106 |
| 39 | Fwd PSH Flags | 0.000000 | 0.000000 |
| 40 | Bwd PSH Flags | 0.000000 | 0.000000 |
| 41 | Fwd URG Flags | 0.000000 | 0.000000 |
| 42 | Bwd URG Flags | 0.000000 | 0.000000 |
| 43 | Max Packet Length | 0.000000 | 0.000000 |
| 44 | Packet Length Variance | 0.000000 | 0.000000 |
| 45 | SYN Flag Count | 0.000000 | 0.000000 |
| 46 | RST Flag Count | 0.000000 | 0.000000 |
| 47 | CWE Flag Count | 0.000000 | 0.000000 |
| 48 | ECE Flag Count | 0.000000 | 0.000000 |
| 49 | Avg Fwd Segment Size | 0.000000 | 0.000000 |
| 50 | Avg Bwd Segment Size | 0.000000 | 0.000000 |
| 51 | Fwd Avg Bytes/Bulk | 0.000000 | 0.000000 |
| 52 | Fwd Avg Packets/Bulk | 0.000000 | 0.000000 |
| 53 | Fwd Avg Bulk Rate | 0.000000 | 0.000000 |
| 54 | Bwd Avg Bytes/Bulk | 0.000000 | 0.000000 |
| 55 | Bwd Avg Packets/Bulk | 0.000000 | 0.000000 |
| 56 | Bwd Avg Bulk Rate | 0.000000 | 0.000000 |
| 57 | Subflow Fwd Packets | 0.000000 | 0.000000 |
| 58 | Subflow Fwd Bytes | 0.000000 | 0.000000 |
| 59 | Subflow Bwd Packets | 0.000000 | 0.000000 |
| 60 | Subflow Bwd Bytes | 0.000000 | 0.000000 |
| 61 | Active Mean | 0.000000 | 0.000000 |
| 62 | Active Max | 0.000000 | 0.000000 |
| 63 | Idle Std | 0.000000 | 0.000000 |
| 64 | Idle Max | 0.000000 | 0.000000 |
| 65 | Idle Min | 0.000000 | 0.000000 |
| 66 | Bwd IAT Min | -0.000059 | 0.000048 |
| 67 | ACK Flag Count | -0.000067 | 0.000122 |
| 68 | Bwd Packet Length Max | -0.000078 | 0.001514 |
| 69 | Bwd IAT Std | -0.000160 | 0.000117 |
| 70 | Idle Mean | -0.000330 | 0.001556 |
| 71 | Packet Length Mean | -0.000616 | 0.000945 |
| 72 | Fwd IAT Total | -0.000893 | 0.003047 |
| 73 | Bwd IAT Mean | -0.001728 | 0.001686 |
| 74 | Fwd IAT Mean | -0.001981 | 0.002425 |
| 75 | Fwd Packets/s | -0.002505 | 0.001777 |
| 76 | Flow IAT Std | -0.002626 | 0.001504 |
| 77 | Flow Packets/s | -0.003350 | 0.002367 |

## Limitations

- Importance measures predictive reliance, not causation.
- Correlated features can distribute or mask importance.
- Low-support classes were excluded from the primary metric.
- Results describe this sampled validation distribution.
- Negative importance means permutation improved the score.
- No test records were accessed.
