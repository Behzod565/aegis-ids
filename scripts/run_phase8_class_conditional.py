
from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ml.evaluation.dataset_loader import iter_split_chunks


MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT = ROOT / "models/phase8_class_conditional"

CHUNK_SIZE = 10_000
PORT_ALTERNATIVES = (80, 443, 8080)
PORT_FEATURE = "Destination Port"


def load_model():
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    processor = bundle["preprocessor"]
    classes = [str(x) for x in bundle["classes"]]

    if not processor._fitted:
        raise RuntimeError("Preprocessor is not fitted.")

    if len(processor.feature_names) != 77:
        raise RuntimeError("Expected 77 features.")

    if list(model.classes_) != classes:
        raise RuntimeError("Model class order mismatch.")

    if PORT_FEATURE not in processor.feature_names:
        raise RuntimeError("Destination Port feature missing.")

    return model, processor, classes


def metric_summary(actual, predicted, classes):
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=classes,
            zero_division=0,
        )
    )

    return {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(classes)
    }


def initialize_scenario():
    return {
        "actual": [],
        "predicted": [],
    }


def main():
    started = time.time()

    model, processor, classes = load_model()

    print("Frozen model:", type(model).__name__)
    print("Features:", len(processor.feature_names))
    print("Classes:", len(classes))
    print("Evaluation: validation only")
    print("Training: not performed")
    print("Test split: not accessed")

    scenarios = {
        "clean": None,
        **{
            f"destination_port_set_{port}": port
            for port in PORT_ALTERNATIVES
        },
    }

    storage = {
        name: initialize_scenario()
        for name in scenarios
    }

    port_distribution = Counter()
    total_records = 0

    # One validation traversal; evaluate all scenarios per chunk.
    for chunk_number, chunk in enumerate(
        iter_split_chunks(
            "validation",
            chunk_size=CHUNK_SIZE,
        ),
        start=1,
    ):
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .astype(str)
            .to_numpy()
        )

        features = chunk.drop(columns=["Label"]).copy()

        # Natural port distribution, grouped by actual class.
        ports = pd.to_numeric(
            features[PORT_FEATURE],
            errors="coerce",
        )

        for label, port in zip(labels, ports):
            if pd.notna(port):
                port_distribution[(label, str(int(port)))] += 1

        # All four scenarios use the same original chunk.
        for scenario, port_value in scenarios.items():

            scenario_features = features.copy()

            if port_value is not None:
                scenario_features[PORT_FEATURE] = port_value

            transformed = processor.transform(scenario_features)

            predictions = model.predict(transformed).astype(str)

            storage[scenario]["actual"].append(labels)
            storage[scenario]["predicted"].append(predictions)

        total_records += len(labels)

        print(
            f"Processed chunk {chunk_number} | "
            f"records: {total_records:,}"
        )

    print("\nValidation traversal completed.")

    actual_reference = None
    clean_predictions = None

    all_metrics = {}
    confusion_matrices = {}
    class_sensitivity = {}

    for scenario in scenarios:
        actual = np.concatenate(storage[scenario]["actual"])
        predicted = np.concatenate(storage[scenario]["predicted"])

        if actual_reference is None:
            actual_reference = actual
            clean_predictions = predicted
        elif not np.array_equal(actual, actual_reference):
            raise RuntimeError("Validation row order mismatch.")

        per_class = metric_summary(actual, predicted, classes)

        all_metrics[scenario] = {
            "records": int(len(actual)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(
                np.mean([per_class[c]["f1"] for c in classes])
            ),
            "per_class": per_class,
        }

        confusion_matrices[scenario] = confusion_matrix(
            actual,
            predicted,
            labels=classes,
        ).tolist()

        if scenario != "clean":
            changed = predicted != clean_predictions

            class_sensitivity[scenario] = {
                label: {
                    "support": int(np.sum(actual == label)),
                    "prediction_flip_rate": (
                        float(np.mean(changed[actual == label]))
                        if np.any(actual == label)
                        else None
                    ),
                    "clean_recall": all_metrics["clean"]
                        ["per_class"][label]["recall"],
                    "perturbed_recall": per_class[label]["recall"],
                    "recall_delta": (
                        per_class[label]["recall"]
                        - all_metrics["clean"]["per_class"][label]["recall"]
                    ),
                    "clean_f1": all_metrics["clean"]
                        ["per_class"][label]["f1"],
                    "perturbed_f1": per_class[label]["f1"],
                    "f1_delta": (
                        per_class[label]["f1"]
                        - all_metrics["clean"]["per_class"][label]["f1"]
                    ),
                }
                for label in classes
            }

        print(f"\n{scenario}")
        print("Accuracy:", all_metrics[scenario]["accuracy"])
        print("Macro F1:", all_metrics[scenario]["macro_f1"])

    distribution = {}

    for (label, port), count in sorted(port_distribution.items()):
        distribution.setdefault(label, {})
        distribution[label][port] = count

    OUTPUT.mkdir(parents=True, exist_ok=True)

    def save_json(filename, payload):
        path = OUTPUT / filename
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print("Saved:", path)

    metadata = {
        "experiment": "Phase 8 class-conditional feature dependence",
        "model": type(model).__name__,
        "evaluation_split": "validation",
        "training_performed": False,
        "test_split_accessed": False,
        "records": total_records,
        "classes": classes,
        "feature_count": len(processor.feature_names),
        "port_alternatives": list(PORT_ALTERNATIVES),
        "chunk_size": CHUNK_SIZE,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "elapsed_seconds": round(time.time() - started, 2),
    }

    save_json("class_metrics.json", {
        "metadata": metadata,
        "scenarios": all_metrics,
    })

    save_json("port_distribution.json", {
        "metadata": metadata,
        "class_port_counts": distribution,
    })

    save_json("class_conditional_sensitivity.json", {
        "metadata": metadata,
        "scenarios": class_sensitivity,
    })

    save_json("confusion_matrices.json", {
        "classes": classes,
        "scenarios": confusion_matrices,
    })

    # Human-readable research report.
    report = [
        "# AEGIS-IDS Phase 8",
        "",
        "## Class-Conditional Feature Dependence Analysis",
        "",
        f"Model: {type(model).__name__}",
        "Evaluation: validation only",
        "Training performed: No",
        "Test split accessed: No",
        f"Validation records: {total_records:,}",
        "",
        "## Baseline performance",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, values in all_metrics["clean"]["per_class"].items():
        report.append(
            f"| {label} | {values['support']} "
            f"| {values['precision']:.6f} "
            f"| {values['recall']:.6f} "
            f"| {values['f1']:.6f} |"
        )

    report += [
        "",
        "## Scenario-level results",
        "",
        "| Scenario | Accuracy | Macro F1 |",
        "|---|---:|---:|",
    ]

    for scenario, values in all_metrics.items():
        report.append(
            f"| {scenario} | {values['accuracy']:.6f} "
            f"| {values['macro_f1']:.6f} |"
        )

    report += [
        "",
        "## Class-conditional sensitivity",
        "",
    ]

    for scenario, values in class_sensitivity.items():
        report += [
            f"### {scenario}",
            "",
            "| Class | Support | Flip rate | Recall delta | F1 delta |",
            "|---|---:|---:|---:|---:|",
        ]

        for label, metrics in values.items():
            report.append(
                f"| {label} | {metrics['support']} "
                f"| {metrics['prediction_flip_rate']:.6f} "
                f"| {metrics['recall_delta']:.6f} "
                f"| {metrics['f1_delta']:.6f} |"
            )

        report.append("")

    report += [
        "## Methodological limitations",
        "",
        "- Port substitutions are synthetic interventions.",
        "- They do not represent realistic traffic transformations.",
        "- Port distributions describe the validation dataset, not all networks.",
        "- Feature dependence does not independently establish data leakage.",
        "- No model training or test-set evaluation was performed.",
        "",
    ]

    report_path = OUTPUT / "phase8_analysis.md"
    report_path.write_text("\n".join(report))

    print("\nSaved:", report_path)
    print("\nPHASE 8 COMPLETED")
    print("Training performed: NO")
    print("Evaluation split: validation")
    print("Test split accessed: NO")


if __name__ == "__main__":
    main()
