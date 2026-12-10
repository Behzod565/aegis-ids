# Phase 8.3 — Bias-Adjusted Feature Association

## Methodology

- Validation sample: 100,000
- Features: 77
- Permutations: 999
- Shared shuffled labels across all features.
- No model training or test-set access.

## Adjusted feature ranking

| Rank | Feature | Observed MI | Null mean | Adjusted MI | p | q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Average Packet Size | 0.46504 | 0.00068 | 0.46436 | 0.0010 | 0.0014 |
| 2 | Packet Length Mean | 0.46384 | 0.00068 | 0.46317 | 0.0010 | 0.0014 |
| 3 | Destination Port | 0.63269 | 0.17176 | 0.46093 | 0.0010 | 0.0014 |
| 4 | Packet Length Std | 0.45565 | 0.00060 | 0.45505 | 0.0010 | 0.0014 |
| 5 | Packet Length Variance | 0.45533 | 0.00060 | 0.45473 | 0.0010 | 0.0014 |
| 6 | Bwd Header Length | 0.45174 | 0.00068 | 0.45106 | 0.0010 | 0.0014 |
| 7 | Bwd Packet Length Mean | 0.45014 | 0.00059 | 0.44955 | 0.0010 | 0.0014 |
| 8 | Avg Bwd Segment Size | 0.45014 | 0.00059 | 0.44955 | 0.0010 | 0.0014 |
| 9 | Init_Win_bytes_backward | 0.41611 | 0.00043 | 0.41568 | 0.0010 | 0.0014 |
| 10 | Max Packet Length | 0.41460 | 0.00060 | 0.41401 | 0.0010 | 0.0014 |
| 11 | Bwd Packet Length Max | 0.41081 | 0.00060 | 0.41022 | 0.0010 | 0.0014 |
| 12 | Total Length of Bwd Packets | 0.39708 | 0.00059 | 0.39649 | 0.0010 | 0.0014 |
| 13 | Subflow Bwd Bytes | 0.39708 | 0.00059 | 0.39649 | 0.0010 | 0.0014 |
| 14 | Flow IAT Max | 0.38570 | 0.00076 | 0.38494 | 0.0010 | 0.0014 |
| 15 | Fwd Packets/s | 0.38377 | 0.00076 | 0.38301 | 0.0010 | 0.0014 |
| 16 | Flow Packets/s | 0.37840 | 0.00081 | 0.37759 | 0.0010 | 0.0014 |
| 17 | Total Length of Fwd Packets | 0.37540 | 0.00068 | 0.37472 | 0.0010 | 0.0014 |
| 18 | Subflow Fwd Bytes | 0.37540 | 0.00068 | 0.37472 | 0.0010 | 0.0014 |
| 19 | Fwd Header Length | 0.37401 | 0.00059 | 0.37341 | 0.0010 | 0.0014 |
| 20 | Fwd IAT Mean | 0.37117 | 0.00059 | 0.37058 | 0.0010 | 0.0014 |

## Destination Port

- Adjusted rank: 3/77
- Observed MI: 0.632686 bits
- Null mean: 0.171756 bits
- Adjusted MI: 0.460931 bits
- Empirical p-value: 0.001000
- BH q-value: 0.001351

## Limitations

- MI estimates depend on discretization choices.
- Null correction does not remove all estimator bias.
- Permutations test label independence under the chosen null.
- The sample is drawn from the existing validation split.
- Statistical association does not establish causality.
- Dataset-specific associations may not generalize to other networks.
