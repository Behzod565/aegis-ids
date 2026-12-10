from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUT = ROOT / "models/phase12_calibration_baseline"
REPORT = ROOT / "reports/phase12_calibration_baseline.md"

CHUNK_SIZE = 10_000
BIN_COUNT = 15


def expected_calibration_error(
    confidence: np.ndarray,
    correctness: np.ndarray,
    bins: int = BIN_COUNT,
) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.digitize(confidence, edges[1:-1], right=False)

    rows = []
    ece = 0.0
    total = len(confidence)

    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())

        if count == 0:
            continue

        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correctness[mask].mean())
        weight = count / total

        ece += weight * abs(accuracy - mean_confidence)

        rows.append({
            "bin": index,
            "lower_bound": float(edges[index]),
            "upper_bound": float(edges[index + 1]),
            "count": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
            "absolute_gap": abs(accuracy - mean_confidence),
        })

    return float(ece), rows


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    classes = [str(value) for value in model.classes_]
    feature_names = list(processor.feature_names)

    if len(feature_names) != 77:
        raise RuntimeError(
            f"Expected 77 features, got {len(feature_names)}"
        )

    if len(classes) != 15:
        raise RuntimeError(
            f"Expected 15 classes, got {len(classes)}"
        )

    print("========== PHASE 12 CALIBRATION BASELINE ==========")
    print("Model:", type(model).__name__)
    print("Features:", len(feature_names))
    print("Classes:", len(classes))
    print("Split: validation")
    print("Calibration fitting: none")
    print("Retraining: no")
    print("Test split access: no")

    probability_chunks = []
    label_chunks = []
    total = 0

    for chunk in iter_split_chunks(
        "validation",
        chunk_size=CHUNK_SIZE,
    ):
        if list(chunk.drop(columns=["Label"]).columns) != feature_names:
            raise RuntimeError("Feature schema/order mismatch.")

        y = chunk["Label"].astype(str).str.strip().to_numpy()

        X = chunk.drop(columns=["Label"])
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        transformed = processor.transform(X)
        probabilities = model.predict_proba(transformed)

        if probabilities.shape != (len(chunk), len(classes)):
            raise RuntimeError("Unexpected probability matrix shape.")

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite predicted probabilities.")

        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise RuntimeError("Predicted probabilities do not sum to 1.")

        probability_chunks.append(probabilities.astype(np.float32))
        label_chunks.append(y)

        total += len(chunk)

        print(f"Processed validation records: {total:,}")

    if total == 0:
        raise RuntimeError("No validation records found.")

    probabilities = np.concatenate(probability_chunks, axis=0)
    y_true = np.concatenate(label_chunks)

    class_to_index = {
        label: index
        for index, label in enumerate(classes)
    }

    unknown = sorted(set(y_true) - set(classes))
    if unknown:
        raise RuntimeError(f"Unknown validation labels: {unknown}")

    y_indices = np.array(
        [class_to_index[label] for label in y_true],
        dtype=np.int64,
    )

    one_hot = np.eye(len(classes), dtype=np.float32)[y_indices]

    predicted_indices = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = predicted_indices == y_indices

    accuracy = float(correctness.mean())
    mean_confidence = float(confidence.mean())

    # Multiclass Brier score: mean of the sum of squared class errors.
    brier_score = float(
        np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    )

    multiclass_log_loss = float(
        log_loss(y_true, probabilities, labels=classes)
    )

    top_label_ece, reliability_rows = expected_calibration_error(
        confidence,
        correctness,
    )

    class_metrics = {}
    classwise_ece_values = []
    classwise_brier_values = []

    class_reliability_rows = []

    for index, label in enumerate(classes):
        class_probability = probabilities[:, index]
        class_correctness = (y_indices == index).astype(np.float32)

        class_ece, class_bins = expected_calibration_error(
            class_probability,
            class_correctness,
        )

        class_brier = float(
            np.mean((class_probability - class_correctness) ** 2)
        )

        support = int(class_correctness.sum())

        class_metrics[label] = {
            "support": support,
            "mean_predicted_probability": float(
                class_probability.mean()
            ),
            "observed_prevalence": float(
                class_correctness.mean()
            ),
            "one_vs_rest_ece": class_ece,
            "one_vs_rest_brier": class_brier,
        }

        classwise_ece_values.append(class_ece)
        classwise_brier_values.append(class_brier)

        for row in class_bins:
            class_reliability_rows.append({
                "class": label,
                **row,
            })

    results = {
        "phase": "12",
        "experiment": "uncalibrated_probability_baseline",
        "model": type(model).__name__,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "evaluation_split": "validation",
        "records": int(total),
        "feature_count": len(feature_names),
        "class_count": len(classes),
        "class_order": classes,
        "accuracy": accuracy,
        "mean_top_label_confidence": mean_confidence,
        "top_label_ece": top_label_ece,
        "multiclass_brier_score": brier_score,
        "multiclass_log_loss": multiclass_log_loss,
        "mean_classwise_ovr_ece": float(
            np.mean(classwise_ece_values)
        ),
        "mean_classwise_ovr_brier": float(
            np.mean(classwise_brier_values)
        ),
        "top_label_reliability_bins": reliability_rows,
        "per_class_calibration": class_metrics,
        "classwise_reliability_bins": class_reliability_rows,
        "model_status": "frozen",
        "calibrator_fitted": False,
        "retrained": False,
        "test_split_accessed": False,
        "limitations": [
            "This is an uncalibrated baseline, not a calibration improvement.",
            "Top-label ECE depends on the selected bin count and boundaries.",
            "Classwise one-vs-rest ECE is also bin-dependent.",
            "Rare classes have limited support and unstable calibration estimates.",
            "Validation results are not a substitute for a new independent evaluation.",
            "No calibration mapping was fitted.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }

    output_json = OUT / "calibration_results.json"
    output_json.write_text(
        json.dumps(results, indent=2) + "\n"
    )

    pd.DataFrame(reliability_rows).to_csv(
        OUT / "top_label_reliability.csv",
        index=False,
    )

    pd.DataFrame(class_reliability_rows).to_csv(
        OUT / "classwise_reliability.csv",
        index=False,
    )

    pd.DataFrame([
        {"class": label, **metrics}
        for label, metrics in class_metrics.items()
    ]).to_csv(
        OUT / "per_class_calibration.csv",
        index=False,
    )

    report = [
        "# Phase 12 — Calibration Baseline",
        "",
        "## Protocol",
        "",
        "- Frozen Phase 3 HistGradientBoostingClassifier.",
        "- Full existing validation split.",
        "- Existing grouped train/validation/test assignments preserved.",
        "- No model retraining or calibration fitting.",
        "- Test split not accessed.",
        "",
        "## Overall results",
        "",
        f"- Records: {total:,}",
        f"- Accuracy: {accuracy:.6f}",
        f"- Mean top-label confidence: {mean_confidence:.6f}",
        f"- Top-label ECE ({BIN_COUNT} bins): {top_label_ece:.6f}",
        f"- Multiclass Brier score: {brier_score:.6f}",
        f"- Multiclass log loss: {multiclass_log_loss:.6f}",
        f"- Mean classwise OVR ECE: {np.mean(classwise_ece_values):.6f}",
        f"- Mean classwise OVR Brier: {np.mean(classwise_brier_values):.6f}",
        "",
        "## Per-class calibration",
        "",
        "| Class | Support | OVR ECE | OVR Brier |",
        "|---|---:|---:|---:|",
    ]

    for label, metrics in class_metrics.items():
        report.append(
            f"| {label} | {metrics['support']} | "
            f"{metrics['one_vs_rest_ece']:.6f} | "
            f"{metrics['one_vs_rest_brier']:.6f} |"
        )

    report.extend([
        "",
        "## Top-label reliability",
        "",
        "| Confidence bin | Records | Mean confidence | Accuracy |",
        "|---|---:|---:|---:|",
    ])

    for row in reliability_rows:
        report.append(
            f"| {row['lower_bound']:.2f}–{row['upper_bound']:.2f} "
            f"| {row['count']} "
            f"| {row['mean_confidence']:.6f} "
            f"| {row['accuracy']:.6f} |"
        )

    report.extend([
        "",
        "## Limitations",
        "",
        "- ECE depends on binning choices.",
        "- Rare-class estimates may be unstable.",
        "- No calibration mapping was fitted.",
        "- This experiment does not establish performance on unseen datasets.",
        "- Validation was used for measurement, not model selection.",
        "",
        "## Integrity",
        "",
        "- Model retrained: No",
        "- Calibrator fitted: No",
        "- Test split accessed: No",
        "",
    ])

    REPORT.write_text("\n".join(report))

    print("\n========== RESULTS ==========")
    print(f"Records:                  {total:,}")
    print(f"Accuracy:                 {accuracy:.6f}")
    print(f"Mean confidence:          {mean_confidence:.6f}")
    print(f"Top-label ECE:            {top_label_ece:.6f}")
    print(f"Multiclass Brier:         {brier_score:.6f}")
    print(f"Multiclass log loss:      {multiclass_log_loss:.6f}")
    print(
        f"Mean classwise OVR ECE:   "
        f"{np.mean(classwise_ece_values):.6f}"
    )
    print(f"\nSaved JSON: {output_json}")
    print(f"Saved report: {REPORT}")
    print(f"Elapsed: {results['elapsed_seconds']} seconds")


if __name__ == "__main__":
    main()
