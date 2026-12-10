from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.evaluation.dataset_loader import iter_split_chunks

ROOT = PROJECT_ROOT
OUTPUT = ROOT / "models" / "phase6_port_only"
REPORTS = ROOT / "reports"
CHUNK_SIZE = 50_000


def normalize_port(value):
    if not np.isfinite(value):
        return "MISSING"
    return str(int(value))


def main():
    started = time.time()

    classes_path = ROOT / "models/baseline_weighted_shuffled/validation_metrics.json"
    classes = json.loads(classes_path.read_text())["class_order"]

    print("[1/3] Learning port-to-class mapping from training split only")
    counts = defaultdict(Counter)
    global_counts = Counter()
    train_records = 0

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        labels = chunk["Label"].astype("string").str.strip().astype(str)
        ports = chunk["Destination Port"].to_numpy(dtype=np.float64)

        for label, port in zip(labels, ports):
            key = normalize_port(port)
            counts[key][label] += 1
            global_counts[label] += 1
            train_records += 1

    if not global_counts:
        raise RuntimeError("Training split is empty.")

    fallback = global_counts.most_common(1)[0][0]
    mapping = {
        port: class_counts.most_common(1)[0][0]
        for port, class_counts in counts.items()
    }

    print(f"Training records: {train_records:,}")
    print(f"Unique training ports: {len(mapping):,}")
    print(f"Fallback class: {fallback}")

    print("\n[2/3] Evaluating on validation split")
    actual = []
    predicted = []
    unseen_records = 0
    validation_records = 0

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        labels = chunk["Label"].astype("string").str.strip().astype(str)
        ports = chunk["Destination Port"].to_numpy(dtype=np.float64)

        for label, port in zip(labels, ports):
            key = normalize_port(port)
            if key not in mapping:
                unseen_records += 1
            actual.append(label)
            predicted.append(mapping.get(key, fallback))
            validation_records += 1

    metrics = {
        "model": "DestinationPortMajorityClassifier",
        "feature": "Destination Port only",
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(
            actual, predicted, labels=classes,
            average="macro", zero_division=0,
        )),
        "weighted_f1": float(f1_score(
            actual, predicted, labels=classes,
            average="weighted", zero_division=0,
        )),
        "classification_report": classification_report(
            actual, predicted, labels=classes,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=classes,
        ).tolist(),
        "class_order": classes,
        "training_records": train_records,
        "validation_records": validation_records,
        "unique_training_ports": len(mapping),
        "unseen_validation_records": unseen_records,
        "unseen_validation_fraction": unseen_records / validation_records,
        "fallback_class": fallback,
        "training_split_only": True,
        "test_split_accessed": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    (OUTPUT / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    report = [
        "# Phase 6 — Destination Port-Only Baseline",
        "",
        "Diagnostic categorical majority-class classifier.",
        "",
        f"- Training records: {train_records:,}",
        f"- Validation records: {validation_records:,}",
        f"- Unique training ports: {len(mapping):,}",
        f"- Unseen validation records: {unseen_records:,}",
        f"- Fallback class: {fallback}",
        f"- Accuracy: {metrics['accuracy']:.6f}",
        f"- Macro F1: {metrics['macro_f1']:.6f}",
        f"- Weighted F1: {metrics['weighted_f1']:.6f}",
        "- Test split accessed: No",
        "",
        "The classifier predicts the most frequent training class for each",
        "destination port. Unseen ports use the overall training majority class.",
        "This is a diagnostic baseline, not a deployable IDS.",
    ]

    (REPORTS / "phase6_port_only.md").write_text("\n".join(report) + "\n")

    print(f"\nAccuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")
    print(f"Unseen validation records: {unseen_records:,}")
    print(f"Elapsed: {time.time() - started:.1f} seconds")
    print("Test split accessed: NO")


if __name__ == "__main__":
    main()
