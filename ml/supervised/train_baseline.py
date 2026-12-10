"""Train and evaluate the streaming CIC-IDS2017 baseline."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.evaluation.dataset_loader import iter_split_chunks
from ml.supervised.baseline import (
    BaselineConfig,
    StreamingPreprocessor,
)
from ml.supervised.shuffling import iter_shuffled_batches


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_REPORT = (
    PROJECT_ROOT / "data/processed/splits/split_report.json"
)


def load_training_class_counts() -> dict[str, int]:
    """Read class counts from training metadata only."""

    with SPLIT_REPORT.open(encoding="utf-8") as file:
        report = json.load(file)

    return {
        name: int(details["records"])
        for name, details
        in report["splits"]["train"]["classes"].items()
    }


def calculate_class_weights(
    counts: dict[str, int],
    maximum: float = 10.0,
) -> dict[str, float]:
    """Calculate capped square-root inverse-frequency weights."""

    if not counts or any(count <= 0 for count in counts.values()):
        raise ValueError(
            "Training class counts must all be positive."
        )

    if maximum <= 0:
        raise ValueError(
            "Maximum class weight must be positive."
        )

    total = sum(counts.values())
    number_of_classes = len(counts)

    return {
        name: min(
            maximum,
            math.sqrt(
                total / (number_of_classes * count)
            ),
        )
        for name, count in counts.items()
    }


def load_training_classes() -> list[str]:
    return sorted(load_training_class_counts())


def fit_preprocessor(
    config: BaselineConfig,
) -> tuple[StreamingPreprocessor, int]:
    """Fit preprocessing statistics using training data only."""

    preprocessor = StreamingPreprocessor()
    records = 0

    for chunk in iter_split_chunks(
        "train",
        chunk_size=config.chunk_size,
    ):
        preprocessor.partial_fit(
            chunk.drop(columns=["Label"])
        )
        records += len(chunk)

    preprocessor.finalize()
    return preprocessor, records


def train_classifier(
    preprocessor: StreamingPreprocessor,
    classes: list[str],
    config: BaselineConfig,
) -> tuple[SGDClassifier, int]:
    """Train incrementally, optionally shuffling across input chunks."""

    classifier = SGDClassifier(
        loss="log_loss",
        alpha=config.alpha,
        random_state=config.random_state,
        class_weight=config.class_weight,
    )

    records = 0
    initialized = False

    for epoch in range(config.epochs):
        source_chunks = iter_split_chunks(
            "train",
            chunk_size=config.chunk_size,
        )

        if config.shuffle_training:
            training_batches = iter_shuffled_batches(
                source_chunks,
                batch_size=config.chunk_size,
                buffer_size=config.shuffle_buffer_size,
                random_state=config.random_state + epoch,
            )
        else:
            training_batches = source_chunks

        epoch_records = 0

        for chunk in training_batches:
            features = chunk.drop(columns=["Label"])
            labels = (
                chunk["Label"]
                .astype("string")
                .str.strip()
                .astype(str)
                .to_numpy()
            )

            transformed = preprocessor.transform(features)

            if not initialized:
                classifier.partial_fit(
                    transformed,
                    labels,
                    classes=np.asarray(classes, dtype=str),
                )
                initialized = True
            else:
                classifier.partial_fit(
                    transformed,
                    labels,
                )

            epoch_records += len(chunk)

        if epoch == 0:
            records = epoch_records

        print(
            f"Training epoch {epoch + 1}/{config.epochs}: "
            f"{epoch_records:,} records processed",
            flush=True,
        )

    return classifier, records


def evaluate_classifier(
    classifier: SGDClassifier,
    preprocessor: StreamingPreprocessor,
    classes: list[str],
    config: BaselineConfig,
) -> tuple[dict, int]:
    """Evaluate using validation data only."""

    actual: list[str] = []
    predicted: list[str] = []
    records = 0

    for chunk in iter_split_chunks(
        "validation",
        chunk_size=config.chunk_size,
    ):
        features = chunk.drop(columns=["Label"])
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .astype(str)
            .to_numpy()
        )

        transformed = preprocessor.transform(features)
        predictions = classifier.predict(transformed)

        actual.extend(labels.tolist())
        predicted.extend(predictions.tolist())
        records += len(chunk)

    report = classification_report(
        actual,
        predicted,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual,
                predicted,
                labels=classes,
                average="weighted",
                zero_division=0,
            )
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=classes,
        ).tolist(),
        "class_order": classes,
        "validation_records": records,
    }

    return metrics, records


def save_artifacts(
    classifier: SGDClassifier,
    preprocessor: StreamingPreprocessor,
    classes: list[str],
    config: BaselineConfig,
    metrics: dict,
    training_records: int,
    validation_records: int,
    elapsed_seconds: float,
) -> None:
    """Save model and experiment metadata."""

    output_dir = PROJECT_ROOT / config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "classifier": classifier,
        "preprocessor": preprocessor,
        "classes": classes,
        "config": config.to_dict(),
        "preprocessing": preprocessor.metadata(),
    }

    joblib.dump(
        model_artifact,
        output_dir / "sgd_log_loss.joblib",
    )

    run_metadata = {
        "model": "SGDClassifier",
        "loss": "log_loss",
        "training_split": "train",
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "training_records": training_records,
        "validation_records": validation_records,
        "features": len(preprocessor.feature_names or []),
        "classes": classes,
        "config": config.to_dict(),
        "class_weight": config.class_weight,
        "training_shuffle": {
            "enabled": config.shuffle_training,
            "buffer_size": (
                config.shuffle_buffer_size
                if config.shuffle_training else None
            ),
            "random_state": (
                config.random_state
                if config.shuffle_training else None
            ),
            "scope": "training_split_only",
        },
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": elapsed_seconds,
    }

    with (output_dir / "run_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(run_metadata, file, indent=2)

    with (output_dir / "validation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)


def run_experiment(config: BaselineConfig) -> dict:
    """Run training-only fitting and validation-only evaluation."""

    start = time.perf_counter()

    print("Loading training class vocabulary...", flush=True)
    classes = load_training_classes()
    print(f"Classes: {len(classes)}", flush=True)

    print("Fitting preprocessing on training data...", flush=True)
    preprocessor, preprocessing_records = fit_preprocessor(
        config
    )
    print(
        f"Preprocessing fitted on "
        f"{preprocessing_records:,} records.",
        flush=True,
    )

    print("Training SGDClassifier...", flush=True)
    print(
        f"Training shuffle enabled: {config.shuffle_training}",
        flush=True,
    )

    classifier, training_records = train_classifier(
        preprocessor,
        classes,
        config,
    )

    print("Evaluating on validation data...", flush=True)
    metrics, validation_records = evaluate_classifier(
        classifier,
        preprocessor,
        classes,
        config,
    )

    elapsed = time.perf_counter() - start

    save_artifacts(
        classifier=classifier,
        preprocessor=preprocessor,
        classes=classes,
        config=config,
        metrics=metrics,
        training_records=training_records,
        validation_records=validation_records,
        elapsed_seconds=elapsed,
    )

    print("\n=== VALIDATION RESULTS ===")
    print(f"Accuracy:    {metrics['accuracy']:.6f}")
    print(f"Macro F1:    {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")
    print(f"Training records:   {training_records:,}")
    print(f"Validation records: {validation_records:,}")
    print(f"Elapsed seconds:    {elapsed:.1f}")
    print(f"Artifacts: {PROJECT_ROOT / config.output_dir}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the streaming CIC-IDS2017 baseline."
    )

    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="Use capped square-root inverse-frequency weights.",
    )
    parser.add_argument(
        "--shuffle-training",
        action="store_true",
        help="Shuffle training records across streaming chunks.",
    )
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=100_000,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the model output directory.",
    )

    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive.")
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.shuffle_buffer_size < args.chunk_size:
        parser.error(
            "--shuffle-buffer-size must be at least --chunk-size."
        )

    weights = None

    if args.weighted:
        counts = load_training_class_counts()
        weights = calculate_class_weights(counts)

        print("Using training-derived class weights:")
        for name, weight in sorted(weights.items()):
            print(f"  {name:35} {weight:.4f}")

    if args.output_dir:
        output_dir = args.output_dir
    elif args.weighted and args.shuffle_training:
        output_dir = "models/baseline_weighted_shuffled"
    elif args.weighted:
        output_dir = "models/baseline_weighted"
    elif args.shuffle_training:
        output_dir = "models/baseline_shuffled"
    else:
        output_dir = "models/baseline"

    config = BaselineConfig(
        chunk_size=args.chunk_size,
        epochs=args.epochs,
        class_weight=weights,
        output_dir=output_dir,
        shuffle_training=args.shuffle_training,
        shuffle_buffer_size=args.shuffle_buffer_size,
    )

    run_experiment(config)


if __name__ == "__main__":
    main()
