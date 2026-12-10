from __future__ import annotations

import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from ml.evaluation.dataset_loader import iter_split_chunks


MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT_DIR = ROOT / "models/phase9_final_test"
CHUNK_SIZE = 10_000


def metrics_from_confusion(cm, classes):
    total = int(cm.sum())
    correct = int(np.trace(cm))

    per_class = {}

    for i, label in enumerate(classes):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        predicted = int(cm[:, i].sum())

        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[label] = {
            "support": support,
            "predicted": predicted,
            "true_positive": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    macro_precision = float(np.mean([
        x["precision"] for x in per_class.values()
    ]))
    macro_recall = float(np.mean([
        x["recall"] for x in per_class.values()
    ]))
    macro_f1 = float(np.mean([
        x["f1"] for x in per_class.values()
    ]))

    weighted_precision = sum(
        x["precision"] * x["support"]
        for x in per_class.values()
    ) / total if total else 0.0

    weighted_recall = sum(
        x["recall"] * x["support"]
        for x in per_class.values()
    ) / total if total else 0.0

    weighted_f1 = sum(
        x["f1"] * x["support"]
        for x in per_class.values()
    ) / total if total else 0.0

    return {
        "records": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": correct / total if total else 0.0,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
    }


def main():
    started = time.time()

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Refusing to overwrite final test results."
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    classes = [str(c) for c in model.classes_]
    class_to_index = {label: i for i, label in enumerate(classes)}

    cm = np.zeros(
        (len(classes), len(classes)),
        dtype=np.int64,
    )

    total_records = 0
    unknown_labels = 0
    chunk_count = 0

    print("========== PHASE 9 FINAL TEST EVALUATION ==========")
    print("Model:", type(model).__name__)
    print("Classes:", len(classes))
    print("Preprocessor:", type(processor).__name__)
    print("Training/retraining: No")
    print("Validation tuning: No")
    print("Test split: FINAL evaluation")
    print("Output:", OUTPUT_DIR)

    print("\n========== EVALUATING TEST SPLIT ==========")

    for chunk in iter_split_chunks(
        "test",
        chunk_size=CHUNK_SIZE,
    ):
        if "Label" not in chunk.columns:
            raise ValueError("Test chunk is missing Label column.")

        y_true = chunk["Label"].astype(str).str.strip().to_numpy()

        X = processor.transform(
            chunk.drop(columns=["Label"])
        )

        y_pred = model.predict(X).astype(str)

        if len(y_true) != len(y_pred):
            raise RuntimeError("Prediction and label lengths differ.")

        for actual, predicted in zip(y_true, y_pred):
            if actual not in class_to_index:
                unknown_labels += 1
                continue

            if predicted not in class_to_index:
                raise RuntimeError(
                    f"Unknown predicted class: {predicted}"
                )

            cm[
                class_to_index[actual],
                class_to_index[predicted],
            ] += 1

        total_records += len(y_true)
        chunk_count += 1

        if chunk_count % 10 == 0:
            print(
                f"Processed {total_records:,} test records "
                f"across {chunk_count} chunks"
            )

    if unknown_labels:
        raise RuntimeError(
            f"Found {unknown_labels} labels absent from model classes. "
            "Evaluation aborted."
        )

    if total_records == 0:
        raise RuntimeError("Test split returned zero records.")

    results = metrics_from_confusion(cm, classes)

    report = {
        "experiment": "AEGIS-IDS Phase 9 Final Test Evaluation",
        "model": type(model).__name__,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "split": "test",
        "chunk_size": CHUNK_SIZE,
        "chunks_processed": chunk_count,
        "classes": classes,
        "metrics": results,
        "confusion_matrix": cm.tolist(),
        "integrity": {
            "model_retrained": False,
            "model_modified": False,
            "test_data_modified": False,
            "validation_used_for_tuning": False,
            "training_split_accessed": False,
            "evaluation_split": "test",
        },
        "runtime_seconds": time.time() - started,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    json_path = OUTPUT_DIR / "final_test_results.json"
    json_path.write_text(json.dumps(report, indent=2))

    matrix_path = OUTPUT_DIR / "confusion_matrix.csv"
    pd.DataFrame(
        cm,
        index=classes,
        columns=classes,
    ).to_csv(matrix_path)

    lines = [
        "# AEGIS-IDS — Phase 9 Final Test Evaluation",
        "",
        "## Evaluation protocol",
        "",
        "- Frozen Phase 3 model.",
        "- Existing fitted preprocessor.",
        "- Untouched test split.",
        "- No retraining or parameter tuning.",
        "- Streaming evaluation.",
        "",
        "## Overall metrics",
        "",
        f"- Test records: {results['records']:,}",
        f"- Correct predictions: {results['correct']:,}",
        f"- Incorrect predictions: {results['incorrect']:,}",
        f"- Accuracy: {results['accuracy']:.6f}",
        f"- Macro precision: {results['macro_precision']:.6f}",
        f"- Macro recall: {results['macro_recall']:.6f}",
        f"- Macro F1: {results['macro_f1']:.6f}",
        f"- Weighted precision: {results['weighted_precision']:.6f}",
        f"- Weighted recall: {results['weighted_recall']:.6f}",
        f"- Weighted F1: {results['weighted_f1']:.6f}",
        "",
        "## Per-class performance",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, item in results["per_class"].items():
        lines.append(
            f"| {label} | {item['support']:,} "
            f"| {item['precision']:.6f} "
            f"| {item['recall']:.6f} "
            f"| {item['f1']:.6f} |"
        )

    lines += [
        "",
        "## Confusion matrix",
        "",
        "Rows represent actual classes; columns represent predicted classes.",
        "",
        "| Actual / Predicted | "
        + " | ".join(classes)
        + " |",
        "|---|"
        + "---:|" * len(classes),
    ]

    for i, label in enumerate(classes):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{int(v):,}" for v in cm[i])
            + " |"
        )

    lines += [
        "",
        "## Integrity",
        "",
        "- Model retrained: No.",
        "- Model modified: No.",
        "- Test data modified: No.",
        "- Validation tuning performed: No.",
        "- Test evaluation performed once by this script.",
        "",
        "## Limitations",
        "",
        "These metrics estimate performance on the held-out portion "
        "of this dataset. They do not establish performance on "
        "different datasets, networks, environments, or future traffic.",
        "",
    ]

    markdown_path = OUTPUT_DIR / "FINAL_TEST_REPORT.md"
    markdown_path.write_text("\n".join(lines))

    print("\n========== FINAL TEST RESULTS ==========")
    print("Records:", f"{results['records']:,}")
    print("Accuracy:", f"{results['accuracy']:.6f}")
    print("Macro Precision:", f"{results['macro_precision']:.6f}")
    print("Macro Recall:", f"{results['macro_recall']:.6f}")
    print("Macro F1:", f"{results['macro_f1']:.6f}")
    print("Weighted F1:", f"{results['weighted_f1']:.6f}")

    print("\n========== PER-CLASS F1 ==========")
    for label, item in results["per_class"].items():
        print(
            f"{label:30} "
            f"support={item['support']:>9,} "
            f"precision={item['precision']:.4f} "
            f"recall={item['recall']:.4f} "
            f"F1={item['f1']:.4f}"
        )

    print("\n========== FILES GENERATED ==========")
    print("JSON:", json_path)
    print("Markdown:", markdown_path)
    print("Confusion matrix:", matrix_path)
    print("\nFINAL TEST EVALUATION COMPLETE.")
    print("Runtime:", f"{time.time() - started:.2f} seconds")


if __name__ == "__main__":
    main()
