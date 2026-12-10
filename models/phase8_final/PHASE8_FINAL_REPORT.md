# AEGIS-IDS — Phase 8 Final Report

## Experimental integrity

- Frozen Phase 3 model.
- Validation split only.
- No retraining.
- No test split access.
- No original dataset or model modifications.

## Negative-value audit

- Validation records: 423,558
- Records with at least one negative audited value: 425

| Feature | Negative values |
|---|---:|
| Flow Duration | 22 |
| Flow IAT Mean | 22 |
| Flow IAT Max | 22 |
| Flow IAT Min | 420 |
| Fwd IAT Min | 4 |
| Fwd Header Length | 5 |
| Bwd Header Length | 5 |
| min_seg_size_forward | 5 |

## Sensitivity experiment

Only negative values in the eight audited features were replaced. All other feature values were preserved.

| Scenario | Correct | Accuracy | Prediction changes | Mean BENIGN probability |
|---|---:|---:|---:|---:|
| original | 420/425 | 0.988235 | 0 | 0.907344 |
| zero_replacement | 420/425 | 0.988235 | 0 | 0.907344 |
| median_replacement | 422/425 | 0.992941 | 2 | 0.910975 |

## Per-class results

### BENIGN

| Scenario | Records | Correct | Prediction changes vs original |
|---|---:|---:|---:|
| original | 392 | 387 | 0 |
| zero_replacement | 392 | 387 | 0 |
| median_replacement | 392 | 389 | 2 |

### DDoS

| Scenario | Records | Correct | Prediction changes vs original |
|---|---:|---:|---:|
| original | 4 | 4 | 0 |
| zero_replacement | 4 | 4 | 0 |
| median_replacement | 4 | 4 | 0 |

### DoS GoldenEye

| Scenario | Records | Correct | Prediction changes vs original |
|---|---:|---:|---:|
| original | 1 | 1 | 0 |
| zero_replacement | 1 | 1 | 0 |
| median_replacement | 1 | 1 | 0 |

### DoS Hulk

| Scenario | Records | Correct | Prediction changes vs original |
|---|---:|---:|---:|
| original | 26 | 26 | 0 |
| zero_replacement | 26 | 26 | 0 |
| median_replacement | 26 | 26 | 0 |

### FTP-Patator

| Scenario | Records | Correct | Prediction changes vs original |
|---|---:|---:|---:|
| original | 2 | 2 | 0 |
| zero_replacement | 2 | 2 | 0 |
| median_replacement | 2 | 2 | 0 |

## Interpretation

This experiment measures how predictions change when negative values in the audited features are synthetically replaced. It does not establish that the replacement values are correct, that the original records are invalid, or that the model generalizes beyond this dataset.

Negative timing values may be sentinel values. The experiment must not be interpreted as proof that all negative values are corruption.

## Earlier Phase 8 findings

- Phase 8.1: Per-class validation performance analysis.
- Phase 8.2: Feature-label mutual information and port association.
- Phase 8.3: Permutation bias-adjusted feature association analysis.
- Phase 8.4.1: Five extreme records were correctly classified.
- Phase 8.4.2: Their predictions were unchanged under zero and clean-BENIGN-median replacement of three extreme features.
- Phase 8.4.3: Full negative-value sensitivity analysis is reported above.

## Integrity declaration

The Phase 3 model was not retrained. The test split was not accessed. All interventions were applied to in-memory copies of validation records. Original data and model files were not modified.
