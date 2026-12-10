from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUT = ROOT / "models/phase12_2_predicted_class_calibration"
REPORT = ROOT / "reports/phase12_2_predicted_class_calibration.md"

CHUNK_SIZE = 10_000
BIN_COUNT = 15


def calibration_bins(confidence, correctness):
    edges = np.linspace(0.0, 1.0, BIN_COUNT + 1)
    indices = np.digitize(confidence, edges[1:-1])

    rows = []
    ece = 0.0
    total = len(confidence)

    for i in range(BIN_COUNT):
        mask = indices == i
        count = int(mask.sum())

        if count == 0:
            continue

        mean_conf = float(confidence[mask].mean())
        accuracy = float(correctness[mask].mean())

        ece += (count / total) * abs(mean_conf - accuracy)

        rows.append({
            "bin": i,
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "count": count,
            "mean_confidence": mean_conf,
            "accuracy": accuracy,
            "gap": abs(mean_conf - accuracy),
        })

    return float(ece), rows


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    classes = [str(c) for c in model.classes_]
    feature_names = list(processor.feature_names)
    class_count = len(classes)

    stats = {
        label: {
            "count": 0,
            "correct": 0,
            "confidence_sum": 0.0,
            "high_confidence_count": 0,
            "high_confidence_correct": 0,
            "confidence_values": [],
            "correctness_values": [],
            "true_support": 0,
        }
        for label in classes
    }

    total = 0
    total_correct = 0
    false_positive = np.zeros(class_count, dtype=np.int64)
    false_negative = np.zeros(class_count, dtype=np.int64)

    print("========== PHASE 12.2 ==========")
    print("Frozen model:", type(model).__name__)
    print("Split: validation")
    print("Calibration fitting: none")
    print("Retraining: no")
    print("Test split access: no")

    class_to_index = {
        label: i for i, label in enumerate(classes)
    }

    for chunk in iter_split_chunks(
        "validation",
        chunk_size=CHUNK_SIZE,
    ):
        X = chunk.drop(columns=["Label"])

        if list(X.columns) != feature_names:
            raise RuntimeError("Feature schema/order mismatch.")

        y = chunk["Label"].astype(str).str.strip().to_numpy()

        unknown = set(y) - set(classes)
        if unknown:
            raise RuntimeError(f"Unknown labels: {unknown}")

        y_idx = np.array(
            [class_to_index[label] for label in y],
            dtype=np.int64,
        )

        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        probabilities = model.predict_proba(
            processor.transform(X)
        )

        predicted_idx = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        correct = predicted_idx == y_idx

        total += len(y)
        total_correct += int(correct.sum())

        for i, label in enumerate(classes):
            predicted_mask = predicted_idx == i
            true_mask = y_idx == i

            false_positive[i] += int(
                np.sum(predicted_mask & ~true_mask)
            )
            false_negative[i] += int(
                np.sum(~predicted_mask & true_mask)
            )

            selected = np.flatnonzero(predicted_mask)

            if len(selected) == 0:
                continue

            item = stats[label]
            selected_conf = confidence[selected]
            selected_correct = correct[selected]

            item["count"] += len(selected)
            item["correct"] += int(selected_correct.sum())
            item["confidence_sum"] += float(
                selected_conf.sum()
            )
            item["true_support"] += int(
                true_mask.sum()
            )

            high = selected_conf >= 0.90
            item["high_confidence_count"] += int(high.sum())
            item["high_confidence_correct"] += int(
                selected_correct[high].sum()
            )

            item["confidence_values"].extend(
                selected_conf.astype(float).tolist()
            )
            item["correctness_values"].extend(
                selected_correct.astype(bool).tolist()
            )

        print(f"Processed: {total:,}")

    results = {}

    for i, label in enumerate(classes):
        item = stats[label]

        confidence = np.asarray(
            item.pop("confidence_values"),
            dtype=np.float64,
        )
        correctness = np.asarray(
            item.pop("correctness_values"),
            dtype=bool,
        )

        if len(confidence):
            ece, bins = calibration_bins(
                confidence,
                correctness,
            )

            results[label] = {
                "predicted_count": item["count"],
                "true_support": item["true_support"],
                "correct_predictions": item["correct"],
                "precision": (
                    item["correct"] / item["count"]
                ),
                "mean_confidence": (
                    item["confidence_sum"] / item["count"]
                ),
                "class_conditional_ece": ece,
                "high_confidence_count": (
                    item["high_confidence_count"]
                ),
                "high_confidence_accuracy": (
                    item["high_confidence_correct"]
                    / item["high_confidence_count"]
                    if item["high_confidence_count"]
                    else None
                ),
                "false_positives": int(false_positive[i]),
                "false_negatives": int(false_negative[i]),
                "reliability_bins": bins,
            }
        else:
            results[label] = {
                "predicted_count": 0,
                "true_support": item["true_support"],
                "correct_predictions": 0,
                "precision": None,
                "mean_confidence": None,
                "class_conditional_ece": None,
                "high_confidence_count": 0,
                "high_confidence_accuracy": None,
                "false_positives": int(false_positive[i]),
                "false_negatives": int(false_negative[i]),
                "reliability_bins": [],
            }

    output = {
        "phase": "12.2",
        "experiment": "predicted_class_conditional_calibration",
        "records": total,
        "accuracy": total_correct / total,
        "classes": classes,
        "per_predicted_class": results,
        "model_status": "frozen",
        "calibrator_fitted": False,
        "retrained": False,
        "test_split_accessed": False,
        "limitations": [
            "Class-conditional ECE is dependent on binning.",
            "Rare predicted classes have limited statistical support.",
            "Calibration is measured on validation data only.",
            "No calibrator was fitted.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }

    output_path = OUT / "predicted_class_calibration.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n")

    rows = []

    for label, item in results.items():
        rows.append({
            "class": label,
            **{
                key: value
                for key, value in item.items()
                if key != "reliability_bins"
            },
        })

    pd.DataFrame(rows).to_csv(
        OUT / "predicted_class_calibration.csv",
        index=False,
    )

    report = [
        "# Phase 12.2 — Predicted-Class Calibration",
        "",
        f"- Validation records: {total:,}",
        f"- Accuracy: {output['accuracy']:.6f}",
        "- Frozen model; no calibration fitting or retraining.",
        "- Test split not accessed.",
        "",
        "| Predicted class | Count | Precision | Mean confidence | Conditional ECE | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for label, item in results.items():
        precision = (
            f"{item['precision']:.6f}"
            if item["precision"] is not None else "N/A"
        )
        mean_conf = (
            f"{item['mean_confidence']:.6f}"
            if item["mean_confidence"] is not None else "N/A"
        )
        ece = (
            f"{item['class_conditional_ece']:.6f}"
            if item["class_conditional_ece"] is not None else "N/A"
        )

        report.append(
            f"| {label} | {item['predicted_count']} "
            f"| {precision} | {mean_conf} | {ece} "
            f"| {item['false_positives']} "
            f"| {item['false_negatives']} |"
        )

    REPORT.write_text("\n".join(report) + "\n")

    print("\n========== PER-PREDICTED-CLASS RESULTS ==========")

    for label, item in results.items():
        print(
            f"{label:30s} "
            f"n={item['predicted_count']:7d} "
            f"precision={item['precision'] if item['precision'] is not None else 'N/A'} "
            f"mean_conf={item['mean_confidence'] if item['mean_confidence'] is not None else 'N/A'} "
            f"ECE={item['class_conditional_ece'] if item['class_conditional_ece'] is not None else 'N/A'} "
            f"FP={item['false_positives']} "
            f"FN={item['false_negatives']}"
        )

    print("\nSaved:", output_path)
    print("Report:", REPORT)
    print("Test split accessed:", output["test_split_accessed"])


if __name__ == "__main__":
    main()
