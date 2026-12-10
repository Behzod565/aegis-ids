from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.evaluation.dataset_loader import iter_split_chunks
from ml.supervised.baseline import StreamingPreprocessor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "models" / "phase6_no_destination_port"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
CHUNK_SIZE = 10_000
SAMPLE_CAP = 10_000
REMOVED_FEATURE = "Destination Port"


def load_classes():
    path = ROOT / "models/baseline_weighted_shuffled/validation_metrics.json"
    return json.loads(path.read_text())["class_order"]


def fit_preprocessor():
    print("[1/5] Fitting 76-feature preprocessor on training split")
    processor = StreamingPreprocessor()
    records = 0

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        features = chunk.drop(columns=["Label", REMOVED_FEATURE])
        processor.partial_fit(features)
        records += len(chunk)

    processor.finalize()

    if len(processor.feature_names) != 76:
        raise RuntimeError("Expected exactly 76 features.")

    print(f"Training records: {records:,}")
    print(f"Features: {len(processor.feature_names)}")
    return processor, records


def collect_stratified_sample(classes):
    print("[2/5] Reproducing deterministic stratified sample")

    rng = np.random.default_rng(RANDOM_STATE)
    reservoirs = {
        label: np.empty((0, 76), dtype=np.float32)
        for label in classes
    }
    keys = {
        label: np.empty(0, dtype=np.float64)
        for label in classes
    }
    seen = {label: 0 for label in classes}

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        labels = (
            chunk["Label"].astype("string").str.strip().astype(str)
        )
        features = chunk.drop(
            columns=["Label", REMOVED_FEATURE]
        ).to_numpy(dtype=np.float32, copy=True)
        features[~np.isfinite(features)] = np.nan

        for label in labels.unique():
            if label not in reservoirs:
                raise ValueError(f"Unexpected training class: {label}")

            rows = features[labels.to_numpy() == label]
            if len(rows) == 0:
                continue

            new_keys = rng.random(len(rows))
            combined_x = np.concatenate([reservoirs[label], rows])
            combined_k = np.concatenate([keys[label], new_keys])
            seen[label] += len(rows)

            keep = min(SAMPLE_CAP, len(combined_k))
            if len(combined_k) > keep:
                selected = np.argpartition(combined_k, keep - 1)[:keep]
            else:
                selected = np.arange(len(combined_k))

            reservoirs[label] = combined_x[selected]
            keys[label] = combined_k[selected]

    samples = []
    sample_labels = []

    for label in classes:
        count = len(reservoirs[label])
        print(f"  {label:30} {count:8,} sampled / {seen[label]:,} available")
        if count:
            samples.append(reservoirs[label])
            sample_labels.extend([label] * count)

    if not samples:
        raise RuntimeError("No training samples collected.")

    return (
        np.concatenate(samples).astype(np.float64),
        np.asarray(sample_labels, dtype=str),
        seen,
    )


def train_model(X, y):
    print("[3/5] Training HistGradientBoostingClassifier")

    counts = pd.Series(y).value_counts().to_dict()
    total = len(y)
    number_of_classes = len(counts)

    weights = {
        label: min(
            10.0,
            float(np.sqrt(total / (number_of_classes * count))),
        )
        for label, count in counts.items()
    }

    sample_weights = np.asarray(
        [weights[label] for label in y],
        dtype=np.float64,
    )

    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=RANDOM_STATE,
        class_weight=None,
    )

    started = time.time()
    model.fit(X, y, sample_weight=sample_weights)
    elapsed = time.time() - started

    print(f"Sample records: {len(y):,}")
    print(f"Training time: {elapsed:.1f} seconds")
    print(f"Iterations: {model.n_iter_}")

    return model, elapsed, weights


def evaluate(model, processor, classes):
    print("[4/5] Evaluating on complete validation split")

    actual = []
    predicted = []

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        features = chunk.drop(columns=["Label", REMOVED_FEATURE])
        X = processor.transform(features)
        y = (
            chunk["Label"].astype("string").str.strip().astype(str).to_numpy()
        )

        predictions = model.predict(X)
        actual.extend(y.tolist())
        predicted.extend(predictions.tolist())

    metrics = {
        "model": "HistGradientBoostingClassifier_without_Destination_Port",
        "removed_feature": REMOVED_FEATURE,
        "feature_count": len(processor.feature_names),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual, predicted, labels=classes,
                average="macro", zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual, predicted, labels=classes,
                average="weighted", zero_division=0,
            )
        ),
        "classification_report": classification_report(
            actual, predicted, labels=classes,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=classes,
        ).tolist(),
        "class_order": classes,
        "validation_records": len(actual),
        "training_split_only": True,
        "test_split_accessed": False,
    }

    print(f"Validation records: {len(actual):,}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")

    return metrics


def save_results(
    model, processor, metrics, training_records,
    sample_size, elapsed, weights, seen,
):
    print("[5/5] Saving ablation artifacts")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "preprocessor": processor,
            "classes": metrics["class_order"],
        },
        OUTPUT / "model.joblib",
    )

    metadata = {
        "experiment": "Phase 6 Destination Port ablation",
        "removed_feature": REMOVED_FEATURE,
        "feature_count": len(processor.feature_names),
        "features": processor.feature_names,
        "training_split": "train",
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "training_records_for_preprocessing": training_records,
        "training_sample_records": sample_size,
        "sample_cap_per_class": SAMPLE_CAP,
        "records_seen_per_class": seen,
        "random_state": RANDOM_STATE,
        "class_weights": weights,
        "elapsed_training_seconds": elapsed,
        "model_parameters": model.get_params(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }

    (OUTPUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    (OUTPUT / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    original_path = ROOT / "models/phase3_hist_gradient/validation_metrics.json"
    original = json.loads(original_path.read_text())

    comparison = {
        "original_77_feature_model": {
            "accuracy": original["accuracy"],
            "macro_f1": original["macro_f1"],
            "weighted_f1": original["weighted_f1"],
        },
        "without_destination_port_76_features": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        "delta_without_port_minus_original": {
            key: metrics[key] - original[key]
            for key in ("accuracy", "macro_f1", "weighted_f1")
        },
        "validation_records_match": (
            metrics["validation_records"] == original["validation_records"]
        ),
        "class_order_matches": (
            metrics["class_order"] == original["class_order"]
        ),
        "test_split_accessed": False,
    }

    (OUTPUT / "comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    lines = [
        "# Phase 6 — Destination Port Ablation",
        "",
        "**Evaluation:** complete validation split",
        "**Test split accessed:** No",
        "",
        "| Metric | Original (77 features) | Ablated (76 features) | Delta |",
        "|---|---:|---:|---:|",
    ]

    for key in ("accuracy", "macro_f1", "weighted_f1"):
        lines.append(
            f"| {key} | {original[key]:.6f} | {metrics[key]:.6f} "
            f"| {metrics[key] - original[key]:+.6f} |"
        )

    lines.extend([
        "",
        "## Methodology",
        "",
        "- Destination Port was excluded from training and validation.",
        "- Preprocessing was fitted on training records only.",
        "- The deterministic stratified sampling procedure was reproduced.",
        "- The original class-weight formula and HGB hyperparameters were retained.",
        "- Evaluation used all validation records and the original 15-class order.",
        "- The test split was not accessed.",
        "",
        "## Per-class validation metrics",
        "",
        "| Class | Original F1 | Ablated F1 | Delta | Support |",
        "|---|---:|---:|---:|---:|",
    ])

    for label in metrics["class_order"]:
        old = original["classification_report"][label]
        new = metrics["classification_report"][label]
        lines.append(
            f"| {label} | {old['f1-score']:.4f} | {new['f1-score']:.4f} "
            f"| {new['f1-score'] - old['f1-score']:+.4f} "
            f"| {int(new['support']):,} |"
        )

    (REPORTS / "phase6_destination_port_ablation.md").write_text(
        "\n".join(lines) + "\n"
    )

    print(f"Model: {OUTPUT / 'model.joblib'}")
    print(f"Metrics: {OUTPUT / 'validation_metrics.json'}")
    print(f"Comparison: {OUTPUT / 'comparison.json'}")
    print(f"Report: {REPORTS / 'phase6_destination_port_ablation.md'}")


def main():
    started = time.time()
    classes = load_classes()

    processor, training_records = fit_preprocessor()
    raw_X, y, seen = collect_stratified_sample(classes)

    X = processor.transform(
        pd.DataFrame(raw_X, columns=processor.feature_names)
    )

    model, elapsed, weights = train_model(X, y)
    metrics = evaluate(model, processor, classes)

    save_results(
        model, processor, metrics, training_records,
        len(y), elapsed, weights, seen,
    )

    print(f"Total elapsed: {time.time() - started:.1f} seconds")
    print("Test split accessed: NO")


if __name__ == "__main__":
    main()
