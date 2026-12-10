from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.evaluation.dataset_loader import iter_split_chunks


ROOT = PROJECT_ROOT
MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
BASELINE_METRICS_PATH = (
    ROOT / "models/phase3_hist_gradient/validation_metrics.json"
)
OUTPUT = ROOT / "models/phase7_robustness"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
CHUNK_SIZE = 10_000
MISSINGNESS_RATES = (0.01, 0.05, 0.10, 0.25)


def load_artifacts():
    print("[1/3] Loading frozen Phase 3 model")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    if not BASELINE_METRICS_PATH.is_file():
        raise FileNotFoundError(BASELINE_METRICS_PATH)

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict):
        raise TypeError("Expected a dictionary model bundle.")

    model = bundle["model"]
    processor = bundle["preprocessor"]
    classes = [str(label) for label in bundle["classes"]]

    if not processor._fitted:
        raise RuntimeError("Saved preprocessor is not fitted.")

    features = processor.feature_names
    if len(features) != 77:
        raise RuntimeError(f"Expected 77 features, found {len(features)}.")
    if model.n_features_in_ != len(features):
        raise RuntimeError("Model and preprocessor feature counts differ.")
    if classes != [str(label) for label in model.classes_]:
        raise RuntimeError("Saved class order does not match model classes.")

    baseline = json.loads(BASELINE_METRICS_PATH.read_text())

    print(f"Model: {type(model).__name__}")
    print(f"Features: {len(features)}")
    print(f"Classes: {len(classes)}")
    print("Training: not performed")

    return model, processor, classes, baseline


def evaluate_scenario(
    name,
    missing_rate,
    model,
    processor,
    classes,
    expected_labels=None,
    clean_predictions=None,
):
    print(f"\nEvaluating: {name}")

    rng = np.random.default_rng(RANDOM_STATE)
    actual_chunks = []
    prediction_chunks = []
    records = 0

    for chunk in iter_split_chunks(
        "validation",
        chunk_size=CHUNK_SIZE,
    ):
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .astype(str)
            .to_numpy()
        )
        features = chunk.drop(columns=["Label"])

        if missing_rate > 0:
            values = features.to_numpy(
                dtype=np.float64,
                copy=True,
            )
            missing_mask = rng.random(values.shape) < missing_rate
            values[missing_mask] = np.nan
            features = pd.DataFrame(
                values,
                columns=processor.feature_names,
            )

        transformed = processor.transform(features)
        predictions = model.predict(transformed)

        actual_chunks.append(labels)
        prediction_chunks.append(predictions.astype(str))
        records += len(labels)

    actual = np.concatenate(actual_chunks)
    predicted = np.concatenate(prediction_chunks)

    if expected_labels is not None:
        if not np.array_equal(actual, expected_labels):
            raise RuntimeError(
                f"Validation row order changed in scenario: {name}"
            )

    report = classification_report(
        actual,
        predicted,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "scenario": name,
        "missing_cell_rate": missing_rate,
        "validation_records": int(records),
        "accuracy": float(accuracy_score(actual, predicted)),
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
    }

    if clean_predictions is not None:
        if len(predicted) != len(clean_predictions):
            raise RuntimeError("Prediction count differs from clean run.")

        metrics["prediction_flip_rate"] = float(
            np.mean(predicted != clean_predictions)
        )

    print(f"Records: {records:,}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.6f}")

    if "prediction_flip_rate" in metrics:
        print(
            "Prediction flip rate: "
            f"{metrics['prediction_flip_rate']:.6f}"
        )

    return actual, predicted, metrics


def save_results(results, classes, baseline, elapsed):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    clean = results["clean"]
    clean_match = all(
        abs(clean[key] - baseline[key]) <= 1e-8
        for key in ("accuracy", "macro_f1", "weighted_f1")
    )

    metadata = {
        "phase": 7,
        "experiment": "Frozen-model validation robustness",
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "training_performed": False,
        "training_split_accessed": False,
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "feature_count": 77,
        "class_count": len(classes),
        "random_state": RANDOM_STATE,
        "chunk_size": CHUNK_SIZE,
        "missingness_rates": list(MISSINGNESS_RATES),
        "missing_value_handling": (
            "Existing training-fitted mean imputation and scaling"
        ),
        "baseline_reproduction_matches_phase3": clean_match,
        "elapsed_seconds": elapsed,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }

    payload = {
        "methodology": (
            "MCAR feature-cell missingness on the validation split; "
            "frozen Phase 3 model and preprocessor"
        ),
        "test_split_accessed": False,
        "results": results,
    }

    (OUTPUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    (OUTPUT / "robustness_metrics.json").write_text(
        json.dumps(payload, indent=2)
    )

    lines = [
        "# AEGIS-IDS Phase 7 — Feature Missingness Robustness",
        "",
        "**Model:** Frozen Phase 3 HistGradientBoostingClassifier",
        "**Evaluation:** Validation split only",
        "**Training performed:** No",
        "**Test split accessed:** No",
        "",
        "## Methodology",
        "",
        "- The original 77-feature model and fitted preprocessor were reused.",
        "- Random cell-level missingness was introduced independently.",
        "- Missing values were handled by the existing training-mean imputer.",
        "- Each scenario used a fixed random seed for reproducibility.",
        "- All scenarios used the same validation records and row order.",
        "- These are synthetic MCAR stress tests, not measured real-world packet loss.",
        "",
        "## Results",
        "",
        "| Scenario | Accuracy | Macro F1 | Weighted F1 | Prediction flips |",
        "|---|---:|---:|---:|---:|",
    ]

    for name, item in results.items():
        flips = item.get("prediction_flip_rate")
        flip_text = "—" if flips is None else f"{flips:.4%}"
        lines.append(
            f"| {name} | {item['accuracy']:.6f} "
            f"| {item['macro_f1']:.6f} "
            f"| {item['weighted_f1']:.6f} "
            f"| {flip_text} |"
        )

    lines.extend([
        "",
        "## Per-class F1",
        "",
        "| Class | Clean F1 | 1% | 5% | 10% | 25% |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    scenario_names = [
        "clean",
        "missing_1pct",
        "missing_5pct",
        "missing_10pct",
        "missing_25pct",
    ]

    for label in classes:
        values = []
        for scenario in scenario_names:
            score = results[scenario]["classification_report"][label][
                "f1-score"
            ]
            values.append(f"{score:.4f}")

        lines.append(f"| {label} | " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- MCAR assumes each feature cell has an independent missingness chance.",
        "- Real telemetry failures may be correlated or feature-specific.",
        "- Results measure sensitivity to this defined corruption process only.",
        "- No claim of production robustness or out-of-distribution generalization is made.",
        "- Rare-class scores must be interpreted alongside their validation supports.",
        "",
        f"Clean metrics reproduce Phase 3 within tolerance: **{metadata['baseline_reproduction_matches_phase3']}**",
        "",
        f"Elapsed time: {elapsed:.1f} seconds",
        "",
    ])

    (REPORTS / "phase7_robustness.md").write_text(
        "\n".join(lines)
    )

    print("\nSaved:")
    print(OUTPUT / "run_metadata.json")
    print(OUTPUT / "robustness_metrics.json")
    print(REPORTS / "phase7_robustness.md")
    print(
        "Clean baseline reproduces Phase 3: "
        f"{metadata['baseline_reproduction_matches_phase3']}"
    )


def main():
    started = time.time()
    model, processor, classes, baseline = load_artifacts()

    results = {}

    actual, clean_predictions, clean_metrics = evaluate_scenario(
        "clean",
        0.0,
        model,
        processor,
        classes,
    )
    results["clean"] = clean_metrics

    for rate in MISSINGNESS_RATES:
        name = f"missing_{int(rate * 100)}pct"
        _, _, metrics = evaluate_scenario(
            name,
            rate,
            model,
            processor,
            classes,
            expected_labels=actual,
            clean_predictions=clean_predictions,
        )
        results[name] = metrics

    elapsed = time.time() - started
    save_results(results, classes, baseline, elapsed)

    print("\n" + "=" * 65)
    print("PHASE 7 FEATURE-MISSINGNESS EXPERIMENT COMPLETED")
    print("Training performed: NO")
    print("Evaluation split: validation")
    print("Test split accessed: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
