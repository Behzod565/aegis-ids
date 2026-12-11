# Phase 16.1 — Cross-Dataset Feature Semantics Audit

## Scope

This audit compares documented metadata and feature names. It does not establish identical extraction semantics.

## Model metadata

- Model SHA256: `eba092d4657c46aff3b49cc06baa9b4dde33738ac65e8a0b86c6cf1dd9239423`
- Expected model features: 77
- External CSV columns: 80

## External CSV feature columns

- `Dst Port`
- `Flow Duration`
- `Tot Fwd Pkts`
- `Tot Bwd Pkts`
- `TotLen Fwd Pkts`
- `TotLen Bwd Pkts`
- `Fwd Pkt Len Max`
- `Fwd Pkt Len Min`
- `Fwd Pkt Len Mean`
- `Fwd Pkt Len Std`
- `Bwd Pkt Len Max`
- `Bwd Pkt Len Min`
- `Bwd Pkt Len Mean`
- `Bwd Pkt Len Std`
- `Flow Byts/s`
- `Flow Pkts/s`
- `Flow IAT Mean`
- `Flow IAT Std`
- `Flow IAT Max`
- `Flow IAT Min`
- `Fwd IAT Tot`
- `Fwd IAT Mean`
- `Fwd IAT Std`
- `Fwd IAT Max`
- `Fwd IAT Min`
- `Bwd IAT Tot`
- `Bwd IAT Mean`
- `Bwd IAT Std`
- `Bwd IAT Max`
- `Bwd IAT Min`
- `Fwd PSH Flags`
- `Bwd PSH Flags`
- `Fwd URG Flags`
- `Bwd URG Flags`
- `Fwd Header Len`
- `Bwd Header Len`
- `Fwd Pkts/s`
- `Bwd Pkts/s`
- `Pkt Len Min`
- `Pkt Len Max`
- `Pkt Len Mean`
- `Pkt Len Std`
- `Pkt Len Var`
- `FIN Flag Cnt`
- `SYN Flag Cnt`
- `RST Flag Cnt`
- `PSH Flag Cnt`
- `ACK Flag Cnt`
- `URG Flag Cnt`
- `CWE Flag Count`
- `ECE Flag Cnt`
- `Down/Up Ratio`
- `Pkt Size Avg`
- `Fwd Seg Size Avg`
- `Bwd Seg Size Avg`
- `Fwd Byts/b Avg`
- `Fwd Pkts/b Avg`
- `Fwd Blk Rate Avg`
- `Bwd Byts/b Avg`
- `Bwd Pkts/b Avg`
- `Bwd Blk Rate Avg`
- `Subflow Fwd Pkts`
- `Subflow Fwd Byts`
- `Subflow Bwd Pkts`
- `Subflow Bwd Byts`
- `Init Fwd Win Byts`
- `Init Bwd Win Byts`
- `Fwd Act Data Pkts`
- `Fwd Seg Size Min`
- `Active Mean`
- `Active Std`
- `Active Max`
- `Active Min`
- `Idle Mean`
- `Idle Std`
- `Idle Max`
- `Idle Min`

## Feature-name alignment

- Column counts match (77). Prior positional mapping is reproducible, but semantic equivalence is not proven.

## Existing project documentation

### README.md

- Line 19: - Feature importance, association, and sensitivity analysis
- Line 111: - Report precision, recall, F1, PR-AUC, false-positive rate, and false-negative rate where appropriate.

### research/methodology.md

- Line 65: - Feature-label association and permutation testing.

### reports/phase14_research_synthesis.md

- Line 66: ## 4. Feature dependence and association
- Line 68: Phases 6 and 8 investigated feature importance and feature-label association.
- Line 78: - Statistically significant bias-adjusted association in Phase 8.3.
- Line 86: Dataset collection characteristics and feature-label associations require further investigation.
- Line 88: ### 4.2 Feature association limitations
- Line 90: Mutual information and permutation importance measure statistical association and predictive dependence.
- Line 236: 3. Destination Port is strongly associated with predictions and deserves further cross-dataset investigation.

### reports/phase15_external_generalization_report.md

- Line 57: | Fwd IAT Std             | 31500000.0000 |   7176512.9267 |        -2.5850 |
- Line 62: | Flow IAT Std            | 24500000.0000 |   7061296.5191 |        -2.2008 |
- Line 73: | Flow IAT Min           |   565942.1400 |  86100000.0000 |        28.8066 |
- Line 74: | Flow IAT Mean          | 21400000.0000 |  86100000.0000 |        14.3639 |
- Line 77: | Bwd IAT Min            | 48900000.0000 |   3204691.8700 |        -5.5017 |
- Line 79: | Bwd IAT Mean           | 53900000.0000 |  11800000.0000 |        -4.7443 |
- Line 85: | Fwd IAT Min            | 52300000.0000 |  86100000.0000 |         3.9334 |

## Evidence gaps

- Exact CICFlowMeter version used for CIC-IDS2017: undocumented.
- Exact CICFlowMeter version used for CSE-CIC-IDS2018: undocumented.
- Identical feature names and positions do not prove identical formulas.
- Timestamp handling, flow timeouts, packet direction, and feature implementation require primary-source verification.

## Conclusion

Feature compatibility remains partially unverified. No causal claim about the external performance failure is justified by this audit alone.

No model training, tuning, or modification was performed.
