# Phase 6 — Destination Port-Only Baseline

Diagnostic categorical majority-class classifier.

- Training records: 1,976,607
- Validation records: 423,558
- Unique training ports: 49,770
- Unseen validation records: 2,511
- Fallback class: BENIGN
- Accuracy: 0.837569
- Macro F1: 0.164607
- Weighted F1: 0.776833
- Test split accessed: No

The classifier predicts the most frequent training class for each
destination port. Unseen ports use the overall training majority class.
This is a diagnostic baseline, not a deployable IDS.
