from __future__ import annotations

import json
import time
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.evaluation.dataset_loader import iter_split_chunks


ROOT = Path.cwd()
OUTPUT = ROOT / "models/phase4_isolation_forest"
REPORTS = ROOT / "reports"

BASELINE_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"

SEED = 42
CHUNK_SIZE = 10_000
BENIGN_SAMPLE_CAP = 50_000
ANOMALY_QUANTILE = 0.99
BENIGN_LABEL = "BENIGN"


def load_baseline():
    print("\n[1/7] Loading Phase 3 reference model")

    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(BASELINE_PATH)

    bundle = joblib.load(BASELINE_PATH)

    for key in ("model", "preprocessor", "classes"):
        if key not in bundle:
            raise ValueError(f"Missing Phase 3 artifact component: {key}")

    print("Loaded seed-42 HistGradientBoosting model.")
    return bundle


def collect_benign_sample():
    print("\n[2/7] Collecting BENIGN training sample only")

    rng = np.random.default_rng(SEED)
    sample = np.empty((0, 77), dtype=np.float32)
    keys = np.empty(0, dtype=np.float64)
    total_benign = 0

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        labels = (
            chunk["Label"].astype("string").str.strip().astype(str)
        )

        mask = labels.to_numpy() == BENIGN_LABEL
        if not mask.any():
            continue

        features = chunk.drop(columns=["Label"]).to_numpy(
            dtype=np.float32, copy=True
        )
        rows = features[mask]
        new_keys = rng.random(len(rows))

        total_benign += len(rows)

        combined_x = np.concatenate((sample, rows), axis=0)
        combined_k = np.concatenate((keys, new_keys))

        keep = min(BENIGN_SAMPLE_CAP, len(combined_k))

        if len(combined_k) > keep:
            selected = np.argpartition(combined_k, keep - 1)[:keep]
            sample = combined_x[selected]
            keys = combined_k[selected]
        else:
            sample = combined_x
            keys = combined_k

    if len(sample) < 1000:
        raise RuntimeError("Insufficient BENIGN training samples.")

    print(f"BENIGN training records scanned: {total_benign:,}")
    print(f"Deterministic sample collected: {len(sample):,}")

    return sample, total_benign


def train_detector(raw_sample, processor):
    print("\n[3/7] Training and independently calibrating Isolation Forest")

    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(raw_sample))

    split = int(len(order) * 0.80)
    fit_indices = order[:split]
    calibration_indices = order[split:]

    fit_raw = raw_sample[fit_indices]
    calibration_raw = raw_sample[calibration_indices]

    columns = processor.feature_names

    fit_frame = pd.DataFrame(fit_raw, columns=columns)
    calibration_frame = pd.DataFrame(
        calibration_raw, columns=columns
    )

    X_fit = processor.transform(fit_frame)
    X_calibration = processor.transform(calibration_frame)

    detector = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=SEED,
    )

    started = time.time()
    detector.fit(X_fit)
    training_seconds = time.time() - started

    # IsolationForest returns lower scores for more anomalous records.
    # Negating the score makes larger values more anomalous.
    calibration_scores = -detector.score_samples(X_calibration)

    threshold = float(
        np.quantile(calibration_scores, ANOMALY_QUANTILE)
    )

    print(f"Detector fitting records: {len(X_fit):,}")
    print(f"Independent calibration records: {len(X_calibration):,}")
    print(f"Calibration quantile: {ANOMALY_QUANTILE:.3f}")
    print(f"Anomaly threshold: {threshold:.8f}")
    print(f"Detector training time: {training_seconds:.1f}s")

    return (
        detector,
        threshold,
        len(X_fit),
        len(X_calibration),
        training_seconds,
    )


def binary_metrics(actual, predicted, scores=None):
    actual = np.asarray(actual, dtype=np.int8)
    predicted = np.asarray(predicted, dtype=np.int8)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    result = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1": float(
            f1_score(actual, predicted, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                actual, predicted,
                average="macro", zero_division=0,
            )
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    if scores is not None:
        result["roc_auc"] = float(
            roc_auc_score(actual, scores)
        )
        result["average_precision"] = float(
            average_precision_score(actual, scores)
        )

    return result


def evaluate(detector, threshold, baseline, processor):
    print("\n[4/7] Evaluating on the complete validation split")
    print("Test split access: disabled")

    actual = []
    baseline_predictions = []
    anomaly_predictions = []
    hybrid_predictions = []
    anomaly_scores = []

    for chunk in iter_split_chunks(
        "validation", chunk_size=CHUNK_SIZE
    ):
        labels = (
            chunk["Label"].astype("string").str.strip().astype(str)
        )

        X = processor.transform(chunk.drop(columns=["Label"]))

        baseline_pred = baseline.predict(X)

        scores = -detector.score_samples(X)
        anomaly_pred = scores > threshold

        # Binary hybrid decision:
        # retain every supervised attack detection and additionally
        # flag anomalous records that the supervised model calls BENIGN.
        supervised_attack = baseline_pred != BENIGN_LABEL
        hybrid_pred = supervised_attack | anomaly_pred

        actual.extend(
            (labels.to_numpy() != BENIGN_LABEL).astype(np.int8)
        )
        baseline_predictions.extend(
            supervised_attack.astype(np.int8)
        )
        anomaly_predictions.extend(
            anomaly_pred.astype(np.int8)
        )
        hybrid_predictions.extend(
            hybrid_pred.astype(np.int8)
        )
        anomaly_scores.extend(scores.tolist())

    actual = np.asarray(actual, dtype=np.int8)
    baseline_predictions = np.asarray(
        baseline_predictions, dtype=np.int8
    )
    anomaly_predictions = np.asarray(
        anomaly_predictions, dtype=np.int8
    )
    hybrid_predictions = np.asarray(
        hybrid_predictions, dtype=np.int8
    )
    anomaly_scores = np.asarray(anomaly_scores, dtype=np.float64)

    if len(actual) != 423558:
        raise RuntimeError(
            f"Unexpected validation size: {len(actual)}"
        )

    results = {
        "supervised_baseline": binary_metrics(
            actual, baseline_predictions
        ),
        "isolation_forest": binary_metrics(
            actual, anomaly_predictions, anomaly_scores
        ),
        "hybrid": binary_metrics(
            actual, hybrid_predictions
        ),
    }

    print(f"Validation records: {len(actual):,}")

    for name, values in results.items():
        print(f"\n{name.upper().replace('_', ' ')}")
        for metric in (
            "accuracy", "precision", "recall",
            "f1", "macro_f1", "false_positive_rate",
        ):
            print(f"  {metric:24} {values[metric]:.6f}")

        if "roc_auc" in values:
            print(f"  {'roc_auc':24} {values['roc_auc']:.6f}")
            print(
                f"  {'average_precision':24} "
                f"{values['average_precision']:.6f}"
            )

    return results, len(actual)


def save_artifacts(
    detector,
    threshold,
    baseline,
    processor,
    results,
    validation_records,
    training_records,
    fit_records,
    calibration_records,
    training_seconds,
):
    print("\n[5/7] Saving Phase 4 artifacts")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "detector": detector,
            "preprocessor": processor,
            "threshold": threshold,
            "baseline_model": baseline,
            "anomaly_quantile": ANOMALY_QUANTILE,
            "benign_label": BENIGN_LABEL,
        },
        OUTPUT / "model.joblib",
    )

    metadata = {
        "phase": 4,
        "model": "IsolationForest",
        "hybrid": (
            "HistGradientBoosting attack prediction OR "
            "IsolationForest anomaly prediction"
        ),
        "random_state": SEED,
        "training_data": "existing train split, BENIGN only",
        "calibration_data": (
            "independent BENIGN subset from existing train split"
        ),
        "evaluation_data": "existing validation split",
        "test_split_accessed": False,
        "training_records_scanned": training_records,
        "detector_fit_records": fit_records,
        "calibration_records": calibration_records,
        "validation_records": validation_records,
        "anomaly_quantile": ANOMALY_QUANTILE,
        "anomaly_threshold": threshold,
        "training_seconds": training_seconds,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }

    (OUTPUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    report = {
        "phase": 4,
        "evaluation": "validation",
        "test_split_accessed": False,
        "validation_records": validation_records,
        "methods": results,
        "threshold_calibration": {
            "data": "BENIGN training records only",
            "quantile": ANOMALY_QUANTILE,
            "threshold": threshold,
        },
    }

    (OUTPUT / "validation_metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    lines = [
        "# AEGIS-IDS Phase 4 — Anomaly Detection and Hybrid IDS",
        "",
        "## Experimental protocol",
        "",
        "- Isolation Forest fitted using BENIGN training records only.",
        "- Threshold calibrated on a separate BENIGN training subset.",
        "- Existing Phase 3 seed-42 model used as supervised reference.",
        "- Hybrid flags supervised attacks OR anomalous records.",
        "- Evaluation performed on the existing validation split.",
        "- Test split accessed: No.",
        "",
        "## Validation results",
        "",
        "| Metric | Supervised | Isolation Forest | Hybrid |",
        "|---|---:|---:|---:|",
    ]

    for metric in (
        "accuracy", "precision", "recall",
        "f1", "macro_f1", "false_positive_rate",
    ):
        lines.append(
            f"| {metric} | "
            f"{results['supervised_baseline'][metric]:.6f} | "
            f"{results['isolation_forest'][metric]:.6f} | "
            f"{results['hybrid'][metric]:.6f} |"
        )

    lines.extend([
        "",
        "## Anomaly ranking metrics",
        "",
        f"- ROC AUC: {results['isolation_forest']['roc_auc']:.6f}",
        f"- Average precision: "
        f"{results['isolation_forest']['average_precision']:.6f}",
        "",
        "## Calibration",
        "",
        f"- Training-only BENIGN calibration quantile: {ANOMALY_QUANTILE}",
        f"- Anomaly threshold: {threshold:.8f}",
        f"- Detector fitting records: {fit_records:,}",
        f"- Calibration records: {calibration_records:,}",
        "",
        "## Limitations",
        "",
        "- CIC-IDS2017 is a public benchmark, not live network traffic.",
        "- Binary attack detection does not identify the attack family.",
        "- The hybrid OR rule can increase false positives.",
        "- A training BENIGN quantile does not guarantee the same "
        "false-positive rate on validation or future traffic.",
        "- The results do not establish detection of genuinely novel attacks.",
        "- The test split remains untouched.",
    ])

    (REPORTS / "phase4_experimental_report.md").write_text(
        "\n".join(lines) + "\n"
    )

    print(f"Model: {OUTPUT / 'model.joblib'}")
    print(f"Metrics: {OUTPUT / 'validation_metrics.json'}")
    print(f"Report: {REPORTS / 'phase4_experimental_report.md'}")


def run_tests():
    print("\n[6/7] Running backend tests")

    import subprocess
    subprocess.run(
        ["python", "-m", "pytest", "backend/tests", "-q"],
        cwd=ROOT,
        check=True,
    )


def main():
    started = time.time()

    baseline_bundle = load_baseline()
    baseline = baseline_bundle["model"]
    processor = baseline_bundle["preprocessor"]

    raw_sample, training_records = collect_benign_sample()

    (
        detector,
        threshold,
        fit_records,
        calibration_records,
        training_seconds,
    ) = train_detector(raw_sample, processor)

    results, validation_records = evaluate(
        detector, threshold, baseline, processor
    )

    print("\n[5/7] Validating experiment integrity")

    assert len(raw_sample) == BENIGN_SAMPLE_CAP
    assert fit_records + calibration_records == BENIGN_SAMPLE_CAP
    assert validation_records == 423558

    save_artifacts(
        detector,
        threshold,
        baseline,
        processor,
        results,
        validation_records,
        training_records,
        fit_records,
        calibration_records,
        training_seconds,
    )

    run_tests()

    print("\n[7/7] Final integrity checks")

    saved = json.loads(
        (OUTPUT / "validation_metrics.json").read_text()
    )
    assert saved["test_split_accessed"] is False
    assert saved["validation_records"] == 423558

    print("\n" + "=" * 72)
    print("PHASE 4 EXPERIMENTS COMPLETED")
    print("=" * 72)
    print(f"Total elapsed: {time.time() - started:.1f} seconds")
    print("Training: BENIGN records from train split only")
    print("Calibration: independent BENIGN training subset")
    print("Evaluation: complete validation split")
    print("Test split accessed: NO")
    print("Backend tests passed.")
    print("\nReview reports/phase4_experimental_report.md")
    print("before declaring Phase 4 complete.")


if __name__ == "__main__":
    main()
