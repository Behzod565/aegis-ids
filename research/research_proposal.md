# Research Proposal and Progress — AEGIS-IDS

## Working title

An Explainable Machine Learning Framework for Network Intrusion Detection: Feature Dependence, Robustness, and Calibration

## Background

Network intrusion detection systems must distinguish benign from suspicious traffic while coping with class imbalance, changing traffic distributions, and the operational cost of false alerts.

Benchmark performance alone does not establish generalization to other datasets or real network environments.

## Problem statement

A model evaluated on a single benchmark may learn dataset-specific patterns and produce unreliable predictions for underrepresented classes. Feature dependence, calibration errors, and robustness to input changes must therefore be investigated alongside aggregate classification performance.

## Aim

Develop and rigorously evaluate a reproducible defensive intrusion detection platform, investigating classification performance, anomaly detection, feature dependence, prediction sensitivity, robustness, and probability calibration.

## Research questions and progress

1. Does hybrid scoring improve detection performance over supervised-only and anomaly-only baselines?

   Status: Supervised and anomaly-detection experiments were conducted separately. A validated hybrid performance advantage has not been established.

2. How does performance change under temporal or cross-dataset evaluation?

   Status: Not yet established. Independent external-dataset evaluation remains future work.

3. How well calibrated are model probabilities?

   Status: Investigated through aggregate and class-conditional calibration analyses. Significant class-specific overconfidence was identified.

4. Can local explanations help characterize model decisions and failure cases?

   Status: Investigated through reference-based local feature ablation and error analysis. These methods measure prediction sensitivity, not causal attribution.

5. Can drift indicators provide useful warnings of changing input distributions?

   Status: Not yet evaluated as a validated operational drift-monitoring system.

## Completed research

Research phases 3–14 investigated:

- Supervised multiclass model comparison and seed stability.
- Isolation Forest anomaly detection.
- Feature importance and Destination Port dependence.
- Synthetic perturbation and missingness experiments.
- Negative-value sensitivity analysis.
- Feature association and permutation testing.
- Local prediction sensitivity and reference dependence.
- Probability calibration and class-specific confidence errors.
- Confusion-pair and error root-cause analysis.
- Inference API integration and software testing.
- Consolidation of research findings and limitations.

Detailed findings are in `reports/phase14_research_synthesis.md`.

## Main measured result

The frozen HistGradientBoosting model achieved the following results on the held-out CIC-IDS2017 test split, evaluated once:

- Accuracy: 0.993755
- Macro F1: 0.854051
- Weighted F1: 0.993992

The difference between aggregate and macro performance highlights the importance of class-wise evaluation. Several minority classes remain substantially more difficult to classify.

## Current limitations

- Evaluation is based on CIC-IDS2017.
- External-dataset and temporal generalization remain untested.
- The experiments do not establish a hybrid model advantage.
- Synthetic robustness experiments do not establish real-world robustness.
- Local feature ablation is reference-dependent.
- Some classes exhibit substantial calibration errors.
- Operational deployment has not been validated.

## Next research phase

Phase 15 — External Dataset Generalization.

Before running external evaluation:
1. Select an independently sourced dataset.
2. Inspect its provenance, license, labels, and collection methodology.
3. Document feature compatibility with the frozen model.
4. Define an explicit feature mapping and missing-feature policy.
5. Establish a leakage-aware evaluation protocol.
6. Freeze the protocol before examining model performance.
7. Report incompatible features and limitations rather than silently manufacturing equivalent inputs.

The CIC-IDS2017 held-out test set must remain untouched.

## Novelty statement

No claim of scientific novelty is made at this stage. A literature review and independent comparative evaluation are required before proposing a novel contribution.
