from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUT = ROOT / "models/phase12_4_confusion_analysis"
REPORT = ROOT / "reports/phase12_4_confusion_analysis.md"

CHUNK_SIZE = 10_000


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    classes = [str(c) for c in model.classes_]
    feature_names = list(processor.feature_names)
    class_to_index = {label: i for i, label in enumerate(classes)}

    confusion = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64,
    )

    pairs = defaultdict(lambda: {
        "count": 0,
        "confidence_sum": 0.0,
        "confidence_ge_90": 0,
        "confidence_ge_99": 0,
        "max_confidence": 0.0,
    })

    total = 0
    correct_total = 0

    print("========== PHASE 12.4 ==========")
    print("Model:", type(model).__name__)
    print("Split: validation")
    print("Retraining: no")
    print("Calibration fitting: none")
    print("Test split access: no")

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
        confidence = probabilities[
            np.arange(len(predicted_idx)),
            predicted_idx,
        ]

        np.add.at(
            confusion,
            (y_idx, predicted_idx),
            1,
        )

        incorrect = predicted_idx != y_idx
        correct_total += int((~incorrect).sum())
        total += len(y)

        for actual_idx, predicted, conf in zip(
            y_idx[incorrect],
            predicted_idx[incorrect],
            confidence[incorrect],
        ):
            actual = classes[actual_idx]
            predicted_label = classes[predicted]

            item = pairs[(actual, predicted_label)]
            item["count"] += 1
            item["confidence_sum"] += float(conf)
            item["confidence_ge_90"] += int(conf >= 0.90)
            item["confidence_ge_99"] += int(conf >= 0.99)
            item["max_confidence"] = max(
                item["max_confidence"],
                float(conf),
            )

        print(f"Processed: {total:,}")

    pair_results = []

    for (actual, predicted), item in pairs.items():
        pair_results.append({
            "actual_class": actual,
            "predicted_class": predicted,
            "count": item["count"],
            "mean_confidence": (
                item["confidence_sum"] / item["count"]
            ),
            "confidence_ge_90": item["confidence_ge_90"],
            "confidence_ge_99": item["confidence_ge_99"],
            "max_confidence": item["max_confidence"],
        })

    pair_results.sort(
        key=lambda x: x["count"],
        reverse=True,
    )

    matrix = {
        actual: {
            predicted: int(confusion[i, j])
            for j, predicted in enumerate(classes)
        }
        for i, actual in enumerate(classes)
    }

    output = {
        "phase": "12.4",
        "experiment": "validation_confusion_pair_analysis",
        "records": total,
        "correct_predictions": correct_total,
        "accuracy": correct_total / total,
        "classes": classes,
        "confusion_matrix": matrix,
        "top_confusion_pairs": pair_results,
        "model_status": "frozen",
        "retrained": False,
        "calibrator_fitted": False,
        "test_split_accessed": False,
        "elapsed_seconds": round(time.time() - started, 2),
    }

    output_path = OUT / "confusion_analysis.json"
    output_path.write_text(
        json.dumps(output, indent=2) + "\n"
    )

    pd.DataFrame(
        confusion,
        index=classes,
        columns=classes,
    ).to_csv(OUT / "confusion_matrix.csv")

    pd.DataFrame(pair_results).to_csv(
        OUT / "confusion_pairs.csv",
        index=False,
    )

    report = [
        "# Phase 12.4 — Confusion-Pair Analysis",
        "",
        f"- Validation records: {total:,}",
        f"- Accuracy: {output['accuracy']:.6f}",
        "- Frozen model; no retraining.",
        "- No calibration fitting.",
        "- Test split not accessed.",
        "",
        "## Top 30 confusion pairs",
        "",
        "| Actual class | Predicted class | Count | Mean confidence | ≥90% confidence | ≥99% confidence |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for item in pair_results[:30]:
        report.append(
            f"| {item['actual_class']} "
            f"| {item['predicted_class']} "
            f"| {item['count']} "
            f"| {item['mean_confidence']:.6f} "
            f"| {item['confidence_ge_90']} "
            f"| {item['confidence_ge_99']} |"
        )

    REPORT.write_text("\n".join(report) + "\n")

    print("\n========== TOP 30 CONFUSION PAIRS ==========")

    for item in pair_results[:30]:
        print(
            f"ACTUAL={item['actual_class']:30s} "
            f"PREDICTED={item['predicted_class']:30s} "
            f"n={item['count']:6d} "
            f"mean_conf={item['mean_confidence']:.5f} "
            f">=90%={item['confidence_ge_90']:5d} "
            f">=99%={item['confidence_ge_99']:5d}"
        )

    print("\n========== TARGETED FALSE POSITIVES ==========")

    for target in [
        "Bot",
        "Web Attack - XSS",
        "Web Attack - Brute Force",
        "DoS Slowhttptest",
        "PortScan",
    ]:
        print(f"\nPredicted as {target}:")

        selected = [
            item for item in pair_results
            if item["predicted_class"] == target
        ]

        for item in selected[:10]:
            print(
                f"  Actual={item['actual_class']:30s} "
                f"count={item['count']:6d} "
                f"mean_conf={item['mean_confidence']:.5f}"
            )

    print("\n========== INTEGRITY ==========")
    print("Records:", total)
    print("Accuracy:", output["accuracy"])
    print("Frozen model:", output["model_status"])
    print("Retrained:", output["retrained"])
    print("Test split accessed:", output["test_split_accessed"])
    print("\nSaved:", output_path)
    print("Report:", REPORT)


if __name__ == "__main__":
    main()
