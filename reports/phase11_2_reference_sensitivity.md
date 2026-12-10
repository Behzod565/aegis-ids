# Phase 11.2 — Reference Sensitivity Analysis

- Model: HistGradientBoostingClassifier
- Training records scanned: 1,976,607
- Median reservoir: 100,000
- Validation samples: 130
- Accuracy on explanation sample: 0.915385
- Mean Spearman: 0.5727854601424797
- Median Spearman: 0.587258129312082
- Top-1 agreement: 0.4385
- Top-10 overlap: 0.5262
- Top-10 Jaccard: 0.3717
- Test split accessed: No
- Retraining: No

## Top 15 mean-reference features

1. Destination Port: 0.39423998
2. Fwd IAT Min: 0.11462831
3. Init_Win_bytes_forward: 0.08811529
4. Init_Win_bytes_backward: 0.08067186
5. Bwd Packets/s: 0.05610868
6. Flow IAT Min: 0.05006042
7. Bwd IAT Mean: 0.04380687
8. Total Length of Fwd Packets: 0.04207333
9. Flow Duration: 0.03730670
10. Idle Mean: 0.03573933
11. Fwd IAT Max: 0.03412849
12. PSH Flag Count: 0.03161139
13. min_seg_size_forward: 0.03138128
14. Flow Bytes/s: 0.02476322
15. Flow IAT Mean: 0.02075096

## Top 15 median-reference features

1. Destination Port: 0.25450209
2. min_seg_size_forward: 0.10949182
3. Init_Win_bytes_backward: 0.08298831
4. Init_Win_bytes_forward: 0.08264177
5. Fwd IAT Min: 0.05327066
6. Flow IAT Max: 0.05127210
7. Bwd Packets/s: 0.05074046
8. Total Length of Fwd Packets: 0.04225665
9. Flow IAT Min: 0.04129244
10. Bwd Packet Length Min: 0.03301246
11. PSH Flag Count: 0.03161139
12. Flow Bytes/s: 0.02702217
13. Flow Duration: 0.02362717
14. Flow IAT Mean: 0.02158846
15. Bwd Packet Length Mean: 0.02032116

## Interpretation

Rank agreement measures robustness to the two training-derived reference choices. This experiment does not establish causality or model correctness. Medians are estimated from a finite training reservoir; correlated features may produce unrealistic synthetic combinations.
