# AEGIS-IDS — Phase 6: Explainability and Feature Audit

## 1. Objectives

Phase 6 investigates which features influence the supervised
HistGradientBoostingClassifier and whether its performance depends
excessively on Destination Port.

All experiments use existing training and validation splits.
The test split remains untouched.

## 2. Permutation Importance

Method:
- Model: Phase 3 HistGradientBoostingClassifier.
- Evaluation: stratified validation sample.
- Sampling: up to 1,000 records per class.
- Repetitions: 5.
- Metric: macro F1.
- Classes with fewer than 30 validation examples excluded
  from the primary importance score.

Sample:
- 9,196 records.
- 12 evaluated classes.
- Baseline sample macro F1: 0.925814.
- Runtime: approximately 365.5 seconds.

Top features:

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | Destination Port | 0.332461 |
| 2 | min_seg_size_forward | 0.079965 |
| 3 | Init_Win_bytes_forward | 0.042801 |
| 4 | Bwd Packet Length Min | 0.036096 |
| 5 | Fwd IAT Min | 0.032829 |
| 6 | Bwd Packets/s | 0.025898 |
| 7 | Total Length of Fwd Packets | 0.024495 |
| 8 | Init_Win_bytes_backward | 0.021933 |
| 9 | Flow Bytes/s | 0.018924 |
| 10 | PSH Flag Count | 0.016629 |

Destination Port was substantially more important than any other
individual feature in this experiment.

Interpretation:
Permutation importance measures predictive reliance, not causation.
Correlated features may share or mask importance. Negative importance
does not establish that a feature is intrinsically harmful.

The importance score is specific to the sampled evaluation population
and must not be compared directly with full-validation macro F1.

## 3. Destination Port Distribution Audit

The existing grouped train/validation assignments were reused.
Conflicting groups were excluded by the dataset loader.

Important observations:

| Class | Training distribution | Validation distribution |
|---|---|---|
| DDoS | Approximately 100% port 80 | 100% port 80 |
| DoS variants | 100% port 80 | 100% port 80 |
| FTP-Patator | 99.98% port 21 | 100% port 21 |
| SSH-Patator | 100% port 22 | 100% port 22 |
| Web attacks | 100% port 80 | 100% port 80 |
| Heartbleed | 100% port 444 | 100% port 444 |
| Infiltration | 100% port 444 | 100% port 444 |
| PortScan | 999 unique ports | 998 unique ports |

BENIGN traffic uses a much wider port distribution.
Its most common ports are 53, 443 and 80 in both splits.

The major port-label associations are consistent between
training and validation.

Interpretation:
Several classes have strong or effectively deterministic port
associations in CIC-IDS2017. This creates a dataset-specific
shortcut-learning risk. It does not establish that Destination Port
is invalid or useless in operational network monitoring.

## 4. Destination Port Ablation

The original model was compared with a model trained without
Destination Port.

Method:
- Same deterministic stratified training sample.
- Same class-weighting formula.
- Same HGB hyperparameters.
- Preprocessing fitted on training data only.
- Complete validation split used for evaluation.
- Test split not accessed.

| Metric | Original, 77 features | Without port, 76 features |
|---|---:|---:|
| Accuracy | 0.994107 | 0.995162 |
| Macro F1 | 0.846026 | 0.774658 |
| Weighted F1 | 0.994335 | 0.995645 |

Macro F1 decreased by 0.071368 after removing Destination Port.
Accuracy and weighted F1 increased slightly.

This shows that the feature contributes substantially to
class-balanced predictive performance, although its contribution
is not uniform across classes.

Notable changes:
- Bot F1: 0.5919 to 0.4903.
- Web Attack - Brute Force: 0.6957 to 0.6453.
- Web Attack - XSS: 0.4052 to 0.3556.
- PortScan: 0.9781 to 0.9971.
- SSH-Patator: 0.9634 to 0.9866.

Heartbleed and Infiltration have only 1 and 6 validation examples,
respectively. Their per-class F1 changes are highly unstable.

## 5. Destination Port-Only Baseline

A categorical majority-label lookup was trained using only
Destination Port.

Method:
- For each port, predict its most frequent training label.
- For unseen ports, predict the overall majority training label.
- No validation labels used to construct the mapping.
- Complete validation split evaluated.

Results:

| Metric | Result |
|---|---:|
| Accuracy | 0.837569 |
| Macro F1 | 0.164607 |
| Weighted F1 | 0.776833 |
| Training records | 1,976,607 |
| Validation records | 423,558 |
| Unique training ports | 49,770 |
| Unseen validation records | 2,511 |

The baseline demonstrates that port-label associations alone
provide substantial predictive information, but are insufficient
for reliable multiclass classification.

The high accuracy must be interpreted alongside the low macro F1
and the large BENIGN class.

This is a diagnostic baseline, not a deployable IDS.

## 6. Overall Findings

The experiments support the following conclusions:

1. Destination Port is the strongest individual feature under
   the Phase 6 permutation-importance experiment.
2. CIC-IDS2017 contains strong port-label associations for
   several attack classes.
3. Removing Destination Port reduces macro F1 substantially,
   while slightly increasing accuracy and weighted F1.
4. Destination Port alone achieves 83.76% accuracy but only
   0.164607 macro F1.
5. Other traffic features provide important complementary
   information for multiclass classification.

The results establish predictive dependence on Destination Port,
but do not prove that the model is overfitting or that the feature
should be removed from a real IDS.

## 7. Limitations

- CIC-IDS2017 is a single dataset and does not establish
  generalization to independent network environments.
- Some classes have very small validation support.
- Permutation importance can be affected by correlated features.
- The port-only classifier is a simple majority-label lookup,
  not a learned traffic-behavior model.
- The Phase 3 HGB model was trained on a class-capped sample,
  not the entire training split.
- No untouched test-set evaluation has been performed.

## 8. Next Phase

Phase 7 should investigate robustness and generalization.

Recommended directions:
- Controlled feature-distribution perturbations.
- Robustness to changes in destination-port associations.
- Sensitivity to missing or altered traffic features.
- Evaluation methodology that preserves group separation.
- Independent-dataset evaluation if a suitable dataset becomes available.

The untouched test split remains reserved for Phase 8.

## 9. Reproducibility and Artifacts

Permutation importance:
- models/phase6_permutation_importance/importance.json
- models/phase6_permutation_importance/importance.csv
- reports/phase6_permutation_importance.md

Destination Port ablation:
- models/phase6_no_destination_port/validation_metrics.json
- models/phase6_no_destination_port/comparison.json
- reports/phase6_destination_port_ablation.md

Port-only baseline:
- models/phase6_port_only/validation_metrics.json
- reports/phase6_port_only.md

Dataset loader:
- ml/evaluation/dataset_loader.py

Test split accessed: No.
