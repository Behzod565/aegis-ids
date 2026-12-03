# Limitations

This file will document limitations discovered during the project.

Initial anticipated limitations:
- Public benchmark datasets may not represent current operational networks.
- Dataset labels may be imperfect.
- Distribution shift can invalidate calibration or conformal assumptions.
- SHAP explanations describe model behavior, not necessarily causal relationships.
- Anomaly scores are not automatically probabilities of maliciousness.
- High benchmark performance does not establish real-world detection effectiveness.

## CIC-IDS2017 conflicting-label audit

An exact feature-vector audit was conducted across all eight processed
CIC-IDS2017 CSV files, comparing the 77 feature columns independently
of the Label column.

The audit identified:
- 2,830,743 total records.
- 309,079 repeated feature-vector occurrences.
- 698 distinct feature groups associated with conflicting labels.
- 7,020 records belonging to these ambiguous groups (0.2480%).
- No hash collisions among the identified conflicting groups after
  comparing their actual feature values.

Conflicting label combinations:
- BENIGN / DoS Hulk: 130 groups.
- BENIGN / PortScan: 564 groups.
- BENIGN / DDoS: 3 groups.
- BENIGN / DoS slowloris: 1 group.

Affected records by label:
- DoS Hulk: 5,224.
- PortScan: 1,053.
- BENIGN: 736.
- DDoS: 6.
- DoS slowloris: 1.

Identical recorded feature vectors with different labels create
ambiguity for supervised learning. The audit does not establish
which label is correct.

Planned treatment:
- Preserve the original processed dataset.
- Exclude all records belonging to conflicting feature groups from
  the primary supervised evaluation.
- Keep identical feature groups together when constructing data splits.
- Conduct a sensitivity analysis to quantify the effect of the
  ambiguous groups on experimental results.

The audit is hash-based, with actual feature-value comparisons
performed for the identified conflicting groups.
