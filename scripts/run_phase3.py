from __future__ import annotations

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import platform
from pathlib import Path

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


ROOT = Path.cwd()
RANDOM_STATE = int(os.environ.get("AEGIS_RANDOM_STATE", "42"))
OUTPUT = (
    ROOT / "models" / "phase3_hist_gradient"
    if RANDOM_STATE == 42
    else ROOT / "models" / f"phase3_hist_gradient_seed_{RANDOM_STATE}"
)
REPORTS = ROOT / "reports"

CHUNK_SIZE = 10_000
SAMPLE_CAP = 10_000

EXISTING = {
    "SGD unweighted": "models/baseline/validation_metrics.json",
    "SGD weighted": "models/baseline_weighted/validation_metrics.json",
    "SGD weighted shuffled": (
        "models/baseline_weighted_shuffled/validation_metrics.json"
    ),
}


def load_classes():
    path = ROOT / EXISTING["SGD weighted shuffled"]
    data = json.loads(path.read_text())
    return data["class_order"]


def fit_preprocessor():
    print("\n[1/6] Fitting preprocessing on training split only")
    processor = StreamingPreprocessor()
    records = 0

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        processor.partial_fit(chunk.drop(columns=["Label"]))
        records += len(chunk)

    processor.finalize()
    print(f"Training records used for preprocessing: {records:,}")
    return processor, records


def collect_stratified_sample(classes):
    print("\n[2/6] Building deterministic stratified training sample")

    rng = np.random.default_rng(RANDOM_STATE)
    reservoirs = {}
    keys = {}
    seen = {label: 0 for label in classes}

    for label in classes:
        reservoirs[label] = np.empty((0, 77), dtype=np.float32)
        keys[label] = np.empty(0, dtype=np.float64)

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        labels = chunk["Label"].astype("string").str.strip().astype(str)
        features = chunk.drop(columns=["Label"]).to_numpy(
            dtype=np.float32, copy=True
        )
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

    X = np.concatenate(samples).astype(np.float64)
    y = np.asarray(sample_labels, dtype=str)

    return X, y, seen


def train_model(X, y):
    print("\n[3/6] Training HistGradientBoostingClassifier")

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
    print(f"Iterations used: {model.n_iter_}")

    return model, elapsed, weights


def evaluate(model, processor, classes):
    print("\n[4/6] Evaluating on the complete validation split")

    actual = []
    predicted = []

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        X = processor.transform(chunk.drop(columns=["Label"]))
        y = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .astype(str)
            .to_numpy()
        )

        predictions = model.predict(X)
        actual.extend(y.tolist())
        predicted.extend(predictions.tolist())

    metrics = {
        "model": "HistGradientBoostingClassifier",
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
    print(f"Accuracy:   {metrics['accuracy']:.6f}")
    print(f"Macro F1:   {metrics['macro_f1']:.6f}")
    print(f"Weighted F1:{metrics['weighted_f1']:.6f}")

    return metrics


def compare_models(new_metrics):
    print("\n[5/6] Comparing all validation experiments")

    results = {}

    for name, relative_path in EXISTING.items():
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing experiment: {path}")

        data = json.loads(path.read_text())
        results[name] = {
            "macro_f1": data["macro_f1"],
            "weighted_f1": data["weighted_f1"],
            "accuracy": data["accuracy"],
        }

    results["HistGradientBoosting"] = {
        "macro_f1": new_metrics["macro_f1"],
        "weighted_f1": new_metrics["weighted_f1"],
        "accuracy": new_metrics["accuracy"],
    }

    ranking = sorted(
        results.items(),
        key=lambda item: item[1]["macro_f1"],
        reverse=True,
    )

    print("\nVALIDATION MODEL RANKING")
    print("-" * 75)

    for rank, (name, metrics) in enumerate(ranking, 1):
        print(
            f"{rank}. {name:30} "
            f"Macro F1={metrics['macro_f1']:.6f} "
            f"Weighted F1={metrics['weighted_f1']:.6f} "
            f"Accuracy={metrics['accuracy']:.6f}"
        )

    return results, ranking


def save_results(
    model, processor, metrics, results, ranking,
    training_records, sample_size, elapsed, weights,
):
    print("\n[6/6] Saving reproducible experiment artifacts")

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
        "model": "HistGradientBoostingClassifier",
        "training_split": "train",
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "training_records_for_preprocessing": training_records,
        "training_sample_records": sample_size,
        "sample_cap_per_class": SAMPLE_CAP,
        "validation_records": metrics["validation_records"],
        "random_state": RANDOM_STATE,
        "class_weights": weights,
        "elapsed_training_seconds": elapsed,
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

    comparison = {
        "experiments": results,
        "ranking_by_validation_macro_f1": [
            {"rank": i, "model": name, **values}
            for i, (name, values) in enumerate(ranking, 1)
        ],
        "test_split_accessed": False,
    }

    (REPORTS / "phase3_model_comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    lines = [
        "# AEGIS-IDS — Phase 3 Model Comparison",
        "",
        "**Evaluation:** validation split only",
        "**Test split accessed:** No",
        "",
        "| Rank | Model | Accuracy | Macro F1 | Weighted F1 |",
        "|---:|---|---:|---:|---:|",
    ]

    for i, (name, values) in enumerate(ranking, 1):
        lines.append(
            f"| {i} | {name} | {values['accuracy']:.6f} "
            f"| {values['macro_f1']:.6f} "
            f"| {values['weighted_f1']:.6f} |"
        )

    lines.extend([
        "",
        "## Methodology",
        "",
        "- Existing group-aware split assignments were preserved.",
        "- Preprocessing statistics were fitted on training records only.",
        "- The nonlinear model used deterministic per-class reservoir sampling.",
        "- Model comparison used validation macro F1.",
        "- The test split was not accessed.",
        "- Results are preliminary and require further robustness analysis.",
        "",
        "## Per-class validation metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ])

    for label in metrics["class_order"]:
        row = metrics["classification_report"][label]
        lines.append(
            f"| {label} | {row['precision']:.4f} "
            f"| {row['recall']:.4f} | {row['f1-score']:.4f} "
            f"| {int(row['support']):,} |"
        )

    (REPORTS / "phase3_model_comparison.md").write_text(
        "\n".join(lines) + "\n"
    )

    print(f"Model: {OUTPUT / 'model.joblib'}")
    print(f"Metrics: {OUTPUT / 'validation_metrics.json'}")
    print(f"Report: {REPORTS / 'phase3_model_comparison.md'}")


def main():
    started = time.time()
    classes = load_classes()

    processor, training_records = fit_preprocessor()

    raw_X, y, seen = collect_stratified_sample(classes)

    if len(raw_X) == 0:
        raise RuntimeError("Empty training sample.")

    X = processor.transform(
        pd.DataFrame(raw_X, columns=processor.feature_names)
    )

    model, training_time, weights = train_model(X, y)

    metrics = evaluate(model, processor, classes)

    results, ranking = compare_models(metrics)

    save_results(
        model, processor, metrics, results, ranking,
        training_records, len(y), training_time, weights,
    )

    print("\nRunning complete backend test suite")
    import subprocess
    subprocess.run(
        ["python", "-m", "pytest", "backend/tests", "-q"],
        check=True,
    )

    print("\n" + "=" * 75)
    print("PHASE 3 EXPERIMENT RUN COMPLETED")
    print(f"Total elapsed: {time.time() - started:.1f} seconds")
    print("Test split accessed: NO")
    print("Review the comparison report before declaring Phase 3 complete.")
    print("=" * 75)


if __name__ == "__main__":
    main()
