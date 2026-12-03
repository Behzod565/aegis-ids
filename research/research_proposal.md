# Research Proposal — AEGIS-IDS

## Working title
An Explainable Hybrid Machine Learning Framework for Network Intrusion Detection Under Distribution Shift

## Background
Network intrusion detection systems must distinguish benign from suspicious traffic while coping with class imbalance, evolving traffic distributions, and the operational cost of false alerts.

## Problem statement
A model evaluated on a convenient random split may not perform reliably when traffic distributions change. Combining supervised classification and anomaly detection may help, but any benefit must be established through controlled experiments rather than assumed.

## Aim
Design and evaluate a reproducible hybrid detection framework, with explainability, calibration, and drift analysis.

## Research questions
1. Does hybrid scoring improve detection performance over supervised-only and anomaly-only baselines?
2. How does performance change under temporal or cross-dataset evaluation?
3. How well calibrated are model probabilities?
4. Can local explanations help characterize model decisions and failure cases?
5. Can drift indicators provide useful warnings of changing input distributions?

## Proposed methodology
1. Review relevant intrusion detection, anomaly detection, explainability, calibration, and concept-drift literature.
2. Inspect and document CIC-IDS2017.
3. Establish leakage-aware preprocessing and evaluation splits.
4. Train simple supervised baselines before more complex models.
5. Evaluate Isolation Forest and an autoencoder as anomaly detectors.
6. Define and tune a hybrid score using validation data only.
7. Evaluate explanations, calibration, and drift on held-out data.
8. Report uncertainty, limitations, and reproducibility details.

## Evaluation
Report precision, recall, F1, PR-AUC, false-positive rate, false-negative rate, confusion matrices, calibration measures, and inference time where appropriate. Include per-class results for imbalanced or multiclass settings.

## Threats to validity
Potential issues include duplicated or correlated flows, dataset-specific artifacts, label quality, temporal leakage, class imbalance, preprocessing leakage, and limited representativeness of benchmark datasets.

## Expected outputs
- Reproducible preprocessing pipeline
- Baseline and hybrid model implementations
- Experiment configurations and results
- Explainability and reliability analysis
- Functional defensive analysis application
- Final technical report

## Novelty statement
No novelty claim is made at this stage. A literature review and experimental comparison are required before identifying a defensible contribution.
