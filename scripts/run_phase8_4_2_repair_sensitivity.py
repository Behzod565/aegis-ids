from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time

import joblib
import numpy as np
import pandas as pd

from ml.evaluation.dataset_loader import iter_split_chunks


MODEL_PATH = PROJECT_ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "models/phase8_4_2_repair_sensitivity"

HEADER_FEATURES = [
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

EXTREME_THRESHOLD = -1_000_000
CHUNK_SIZE = 10_000


def confidence_summary(model, processor, frame):
    X = processor.transform(frame.drop(columns=["Label"]))
    probabilities = model.predict_proba(X)
    predictions = model.predict(X).astype(str)

    classes = [str(c) for c in model.classes_]
    benign_index = classes.index("BENIGN")

    results = []

    for i in range(len(frame)):
        max_index = int(np.argmax(probabilities[i]))

        results.append({
            "actual": str(frame.iloc[i]["Label"]),
            "predicted": str(predictions[i]),
            "correct": str(frame.iloc[i]["Label"]) == str(predictions[i]),
            "max_confidence": float(probabilities[i, max_index]),
            "benign_probability": float(probabilities[i, benign_index]),
        })

    return results


def main():
    started = time.time()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    print("========== MODEL VERIFICATION ==========")
    print("Model:", type(model).__name__)
    print("Preprocessor:", type(processor).__name__)
    print("Classes:", len(model.classes_))
    print("Retraining: No")
    print("Test split access: No")

    extreme_rows = []
    clean_benign_values = []
    validation_position = 0
    clean_benign_count = 0

    print("\n========== SCANNING VALIDATION ==========")

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        numeric = chunk[HEADER_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        extreme_mask = (
            numeric < EXTREME_THRESHOLD
        ).any(axis=1)

        benign_mask = (
            chunk["Label"].astype("string").str.strip().eq("BENIGN")
        )

        clean_mask = (
            benign_mask
            & numeric.notna().all(axis=1)
            & (numeric >= 0).all(axis=1)
            & ~extreme_mask
        )

        clean_values = numeric.loc[clean_mask]

        if len(clean_values):
            clean_benign_values.append(
                clean_values.to_numpy(dtype=np.float64)
            )
            clean_benign_count += len(clean_values)

        for local_index in np.flatnonzero(extreme_mask.to_numpy()):
            row = chunk.iloc[[int(local_index)]].copy()

            extreme_rows.append({
                "validation_position": validation_position + int(local_index),
                "frame": row,
                "features": {
                    feature: float(numeric.iloc[local_index][feature])
                    for feature in HEADER_FEATURES
                },
            })

        validation_position += len(chunk)

    print("Validation records scanned:", f"{validation_position:,}")
    print("Extreme records identified:", len(extreme_rows))
    print("Clean BENIGN records for medians:", f"{clean_benign_count:,}")

    if len(extreme_rows) != 5:
        raise RuntimeError(
            f"Expected exactly 5 extreme records, found {len(extreme_rows)}. "
            "Stopping without running the experiment."
        )

    if not clean_benign_values:
        raise RuntimeError("No clean BENIGN records available for medians.")

    median_values = np.median(
        np.concatenate(clean_benign_values, axis=0),
        axis=0,
    )

    median_replacements = {
        feature: float(median_values[i])
        for i, feature in enumerate(HEADER_FEATURES)
    }

    print("\n========== REPLACEMENT VALUES ==========")
    print("Zero replacement:", {f: 0.0 for f in HEADER_FEATURES})
    print("Clean BENIGN medians:", median_replacements)

    records = []

    for item in extreme_rows:
        original = item["frame"].copy()

        zero_repaired = original.copy()
        zero_repaired.loc[:, HEADER_FEATURES] = 0.0

        median_repaired = original.copy()
        for feature in HEADER_FEATURES:
            median_repaired.loc[:, feature] = median_replacements[feature]

        original_result = confidence_summary(
            model, processor, original
        )[0]

        zero_result = confidence_summary(
            model, processor, zero_repaired
        )[0]

        median_result = confidence_summary(
            model, processor, median_repaired
        )[0]

        records.append({
            "validation_position": item["validation_position"],
            "actual": str(original.iloc[0]["Label"]),
            "original_features": item["features"],
            "original": original_result,
            "zero_replacement": zero_result,
            "median_replacement": median_result,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "Phase 8.4.2 - Controlled Feature-Repair Sensitivity",
        "model": "Frozen Phase 3 HistGradientBoostingClassifier",
        "validation_records_scanned": validation_position,
        "extreme_records": len(records),
        "clean_benign_records_for_medians": clean_benign_count,
        "median_replacements": median_replacements,
        "threshold": EXTREME_THRESHOLD,
        "records": records,
        "training_performed": False,
        "test_split_accessed": False,
        "dataset_modified": False,
        "model_modified": False,
        "interpretation_limit": (
            "Synthetic feature interventions measure prediction sensitivity; "
            "they do not establish the correct repaired values or prove "
            "that the original records are harmless."
        ),
    }

    output_path = OUTPUT_DIR / "repair_sensitivity.json"
    output_path.write_text(json.dumps(report, indent=2))

    print("\n========== EXPERIMENT RESULTS ==========")

    for item in records:
        print(f"\nValidation position: {item['validation_position']}")

        for scenario in (
            "original",
            "zero_replacement",
            "median_replacement",
        ):
            result = item[scenario]
            print(
                f"{scenario:20} "
                f"prediction={result['predicted']:25} "
                f"correct={str(result['correct']):5} "
                f"confidence={result['max_confidence']:.6f} "
                f"BENIGN_probability={result['benign_probability']:.6f}"
            )

    print("\n========== AGGREGATE SUMMARY ==========")

    for scenario in (
        "original",
        "zero_replacement",
        "median_replacement",
    ):
        results = [item[scenario] for item in records]

        print(f"\n{scenario}")
        print(
            "Correct:",
            sum(result["correct"] for result in results),
            "/",
            len(results),
        )
        print(
            "BENIGN predictions:",
            sum(result["predicted"] == "BENIGN" for result in results),
        )
        print(
            "Mean BENIGN probability:",
            f"{np.mean([r['benign_probability'] for r in results]):.6f}",
        )
        print(
            "Mean maximum confidence:",
            f"{np.mean([r['max_confidence'] for r in results]):.6f}",
        )

    print("\n========== INTEGRITY ==========")
    print("Original model modified: No")
    print("Dataset modified: No")
    print("Training performed: No")
    print("Test split accessed: No")
    print("Output:", output_path)
    print("Runtime:", f"{time.time() - started:.2f} seconds")
    print("Experiment complete.")


if __name__ == "__main__":
    main()
