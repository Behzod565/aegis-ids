from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from ml.evaluation.dataset_loader import iter_split_chunks


MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT = ROOT / "models/phase7_robustness"
SEED = 42
CHUNK_SIZE = 10_000

NUMERIC_FEATURES = [
    "min_seg_size_forward",
    "Init_Win_bytes_forward",
    "Bwd Packet Length Min",
    "Fwd IAT Min",
]

RELATIVE_LEVELS = (0.05, 0.10)
PORT_ALTERNATIVES = (80, 443, 8080)


def load_model():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]
    classes = [str(x) for x in bundle["classes"]]

    if not processor._fitted:
        raise RuntimeError("Preprocessor is not fitted.")
    if len(processor.feature_names) != 77:
        raise RuntimeError("Expected 77 model features.")
    if list(model.classes_) != classes:
        raise RuntimeError("Model class order mismatch.")

    names = processor.feature_names
    required = ["Destination Port", *NUMERIC_FEATURES]
    missing = [name for name in required if name not in names]
    if missing:
        raise RuntimeError(f"Missing model features: {missing}")

    return model, processor, classes


def evaluate(model, processor, classes, scenarios):
    results = {}
    actual_reference = None
    clean_predictions = None

    for scenario_name, transform in scenarios:
        print(f"\nEvaluating: {scenario_name}")
        actual_parts = []
        prediction_parts = []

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
            features = chunk.drop(columns=["Label"]).copy()
            transform(features)

            transformed = processor.transform(features)
            predictions = model.predict(transformed).astype(str)

            actual_parts.append(labels)
            prediction_parts.append(predictions)

        actual = np.concatenate(actual_parts)
        predicted = np.concatenate(prediction_parts)

        if actual_reference is None:
            actual_reference = actual
            clean_predictions = predicted
        elif not np.array_equal(actual, actual_reference):
            raise RuntimeError("Validation row order changed.")

        metrics = {
            "scenario": scenario_name,
            "records": int(len(actual)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(
                f1_score(
                    actual, predicted, labels=classes,
                    average="macro", zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    actual, predicted, labels=classes,
                    average="weighted", zero_division=0
                )
            ),
            "prediction_flip_rate": (
                None if scenario_name == "clean"
                else float(np.mean(predicted != clean_predictions))
            ),
        }
        results[scenario_name] = metrics

        print(f"Records: {len(actual):,}")
        print(f"Accuracy: {metrics['accuracy']:.6f}")
        print(f"Macro F1: {metrics['macro_f1']:.6f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.6f}")
        if metrics["prediction_flip_rate"] is not None:
            print(
                "Prediction flip rate: "
                f"{metrics['prediction_flip_rate']:.6f}"
            )

    return results


def main():
    started = time.time()
    model, processor, classes = load_model()
    print("Frozen model:", type(model).__name__)
    print("Features:", len(processor.feature_names))
    print("Evaluation: validation only")
    print("Training: not performed")

    scenarios = [("clean", lambda frame: None)]

    for feature in NUMERIC_FEATURES:
        for level in RELATIVE_LEVELS:
            for direction in (-1, 1):
                name = (
                    f"{feature.replace(' ', '_')}_"
                    f"{'minus' if direction < 0 else 'plus'}_"
                    f"{int(level * 100)}pct"
                )

                def transform(frame, f=feature, l=level, d=direction):
                    values = pd.to_numeric(
                        frame[f], errors="coerce"
                    ).to_numpy(dtype=np.float64)
                    finite = np.isfinite(values)
                    values[finite] = np.maximum(
                        0.0, values[finite] * (1.0 + d * l)
                    )
                    frame[f] = values

                scenarios.append((name, transform))

    for port in PORT_ALTERNATIVES:
        def transform_port(frame, value=port):
            frame["Destination Port"] = value

        scenarios.append((f"destination_port_set_{port}", transform_port))

    results = evaluate(model, processor, classes, scenarios)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "Phase 7 controlled feature perturbation",
        "model": type(model).__name__,
        "evaluation_split": "validation",
        "training_performed": False,
        "test_split_accessed": False,
        "random_seed": SEED,
        "numeric_features": NUMERIC_FEATURES,
        "relative_levels": list(RELATIVE_LEVELS),
        "destination_port_alternatives": list(PORT_ALTERNATIVES),
        "methodology": (
            "One feature changed per scenario. Four nonnegative numerical "
            "features receive relative perturbations. Destination Port is "
            "separately set to fixed alternative values. These are synthetic "
            "sensitivity tests, not realistic traffic transformations."
        ),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "elapsed_seconds": round(time.time() - started, 2),
        "results": results,
    }

    output_path = OUTPUT / "perturbation_metrics.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n")

    report = [
        "# AEGIS-IDS Phase 7 — Controlled Feature Perturbation",
        "",
        "**Model:** Frozen Phase 3 HistGradientBoostingClassifier",
        "**Evaluation:** Validation split only",
        "**Training performed:** No",
        "**Test split accessed:** No",
        "",
        "## Methodology",
        "",
        payload["methodology"],
        "",
        "## Results",
        "",
        "| Scenario | Accuracy | Macro F1 | Weighted F1 | Flip rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for name, metric in results.items():
        flip = metric["prediction_flip_rate"]
        report.append(
            f"| {name} | {metric['accuracy']:.6f} "
            f"| {metric['macro_f1']:.6f} "
            f"| {metric['weighted_f1']:.6f} "
            f"| {'—' if flip is None else f'{flip:.6f}'} |"
        )

    report += [
        "",
        "## Limitations",
        "",
        "- Independent feature changes can create implausible feature combinations.",
        "- Fixed port substitutions are sensitivity probes, not attack simulations.",
        "- Results do not establish real-world generalization.",
        "- No model training or test-set evaluation was performed.",
        "",
    ]

    report_path = OUTPUT / "phase7_perturbation.md"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report))

    print("\nSaved:")
    print(output_path)
    print(report_path)
    print("\nPHASE 7 PERTURBATION EXPERIMENT COMPLETED")
    print("Training performed: NO")
    print("Evaluation split: validation")
    print("Test split accessed: NO")


if __name__ == "__main__":
    main()
