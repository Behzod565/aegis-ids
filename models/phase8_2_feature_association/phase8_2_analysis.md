# Phase 8.2 — Feature Association Analysis

## Experimental scope

- Validation records: 423,558
- Features: 77
- Classes: 15
- Training performed: No
- Test split accessed: No

## Top 15 features by mutual information

| Rank | Feature | MI (bits) | Normalized MI |
|---:|---|---:|---:|
| 1 | Destination Port | 0.629275 | 0.570654 |
| 2 | Average Packet Size | 0.465311 | 0.421965 |
| 3 | Packet Length Mean | 0.463260 | 0.420104 |
| 4 | Packet Length Std | 0.457104 | 0.414522 |
| 5 | Packet Length Variance | 0.456910 | 0.414346 |
| 6 | Bwd Header Length | 0.452449 | 0.410301 |
| 7 | Bwd Packet Length Mean | 0.450843 | 0.408844 |
| 8 | Avg Bwd Segment Size | 0.450843 | 0.408844 |
| 9 | Max Packet Length | 0.415138 | 0.376465 |
| 10 | Bwd Packet Length Max | 0.407821 | 0.369830 |
| 11 | Init_Win_bytes_backward | 0.404393 | 0.366721 |
| 12 | Total Length of Bwd Packets | 0.397242 | 0.360236 |
| 13 | Subflow Bwd Bytes | 0.397242 | 0.360236 |
| 14 | Flow IAT Max | 0.383252 | 0.347550 |
| 15 | Fwd Packets/s | 0.382847 | 0.347182 |

## Destination Port findings

- Mutual-information rank: 1/77
- Port-label mutual information: 0.629275 bits
- Permutation-test observed MI: 0.632686 bits
- Permutation empirical p-value: 0.005000

## Interpretation limitations

- Association does not establish causation.
- Quantile discretization affects numeric-feature MI estimates.
- High-cardinality features can have upward-biased MI estimates.
- Rare classes have limited statistical support.
- Permutation results apply to the specified sample and null procedure.
- Validation-set analysis does not establish generalization to other networks.
