from __future__ import annotations

import sys
import json
import time
from pathlib import Path
from collections import Counter, defaultdict

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUT = ROOT / "models/phase8_final"

AUDITED_FEATURES = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

CHUNK_SIZE = 10_000
EXPECTED_AFFECTED = 425


def predict_scenario(model, processor, frame):
    X = processor.transform(frame.drop(columns=["Label"]))
    predictions = model.predict(X).astype(str)
    probabilities = model.predict_proba(X)

    classes = [str(c) for c in model.classes_]
    benign_index = classes.index("BENIGN")

    results = []

    for i in range(len(frame)):
        max_index = int(np.argmax(probabilities[i]))

        results.append({
            "predicted": str(predictions[i]),
            "correct": str(predictions[i]) == str(frame.iloc[i]["Label"]),
            "max_confidence": float(probabilities[i, max_index]),
            "benign_probability": float(probabilities[i, benign_index]),
        })

    return results


def summarize(results, labels):
    predictions = [r["predicted"] for r in results]

    return {
        "records": len(results),
        "correct": sum(r["correct"] for r in results),
        "accuracy": float(np.mean([r["correct"] for r in results])),
        "prediction_changes_vs_original": None,
        "benign_predictions": predictions.count("BENIGN"),
        "mean_max_confidence": float(
            np.mean([r["max_confidence"] for r in results])
        ),
        "mean_benign_probability": float(
            np.mean([r["benign_probability"] for r in results])
        ),
        "per_class": {},
    }


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]

    print("========== PHASE 8 FINAL EXPERIMENT ==========")
    print("Model:", type(model).__name__)
    print("Classes:", len(model.classes_))
    print("Retraining: No")
    print("Test split access: No")

    affected_rows = []
    reference_values = []
    validation_count = 0
    negative_counts = Counter()

    print("\n========== VALIDATION AUDIT ==========")

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        numeric = chunk[AUDITED_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        negative_mask = numeric.lt(0).any(axis=1)

        for feature in AUDITED_FEATURES:
            negative_counts[feature] += int(
                numeric[feature].lt(0).sum()
            )

            values = numeric[feature].to_numpy(dtype=np.float64)
            valid = values[np.isfinite(values) & (values >= 0)]

            if len(valid):
                reference_values.append((feature, valid.copy()))

        positions = np.flatnonzero(negative_mask.to_numpy())

        for position in positions:
            row = chunk.iloc[[int(position)]].copy()

            affected_rows.append({
                "position": validation_count + int(position),
                "frame": row,
            })

        validation_count += len(chunk)

    print("Validation records:", f"{validation_count:,}")
    print("Affected records:", f"{len(affected_rows):,}")
    print("\nNegative values by feature:")

    for feature in AUDITED_FEATURES:
        print(f"{feature:30} {negative_counts[feature]:,}")

    if len(affected_rows) != EXPECTED_AFFECTED:
        raise RuntimeError(
            f"Expected {EXPECTED_AFFECTED} affected records, "
            f"found {len(affected_rows)}. Stopping."
        )

    # Calculate nonnegative validation medians for sensitivity analysis.
    collected = defaultdict(list)

    for feature, values in reference_values:
        collected[feature].append(values)

    medians = {
        feature: float(np.median(np.concatenate(collected[feature])))
        for feature in AUDITED_FEATURES
    }

    original_frames = [item["frame"] for item in affected_rows]
    original_frame = pd.concat(original_frames, ignore_index=True)

    zero_frame = original_frame.copy()
    median_frame = original_frame.copy()

    for feature in AUDITED_FEATURES:
        numeric_original = pd.to_numeric(
            original_frame[feature], errors="coerce"
        )

        negative = numeric_original < 0

        zero_frame.loc[negative, feature] = 0.0
        median_frame.loc[negative, feature] = medians[feature]

    print("\n========== REPLACEMENT MEDIANS ==========")

    for feature, value in medians.items():
        print(f"{feature:30} {value}")

    print("\n========== RUNNING PREDICTIONS ==========")

    original_results = predict_scenario(
        model, processor, original_frame
    )
    zero_results = predict_scenario(
        model, processor, zero_frame
    )
    median_results = predict_scenario(
        model, processor, median_frame
    )

    scenarios = {
        "original": original_results,
        "zero_replacement": zero_results,
        "median_replacement": median_results,
    }

    original_predictions = [
        result["predicted"] for result in original_results
    ]

    summaries = {}

    for name, results in scenarios.items():
        summary = summarize(
            results,
            original_frame["Label"].astype(str).tolist(),
        )

        summary["prediction_changes_vs_original"] = sum(
            result["predicted"] != original_predictions[i]
            for i, result in enumerate(results)
        )

        by_class = defaultdict(list)

        for i, result in enumerate(results):
            label = str(original_frame.iloc[i]["Label"])
            by_class[label].append(result)

        for label, class_results in sorted(by_class.items()):
            summary["per_class"][label] = {
                "records": len(class_results),
                "correct": sum(r["correct"] for r in class_results),
                "prediction_changes_vs_original": sum(
                    r["predicted"] != original_predictions[
                        next(
                            j for j in range(len(results))
                            if str(original_frame.iloc[j]["Label"]) == label
                            and results[j] is r
                        )
                    ]
                    for r in class_results
                ),
            }

        summaries[name] = summary

    records = []

    for i, item in enumerate(affected_rows):
        records.append({
            "validation_position": item["position"],
            "actual": str(original_frame.iloc[i]["Label"]),
            "negative_features": [
                feature
                for feature in AUDITED_FEATURES
                if float(pd.to_numeric(
                    original_frame.iloc[i][feature],
                    errors="coerce"
                )) < 0
            ],
            "original": original_results[i],
            "zero_replacement": zero_results[i],
            "median_replacement": median_results[i],
        })

    report = {
        "experiment": "Phase 8.4.3 - Full Negative-Value Sensitivity",
        "validation_records": validation_count,
        "affected_records": len(affected_rows),
        "audited_features": AUDITED_FEATURES,
        "negative_counts_by_feature": dict(negative_counts),
        "replacement_medians": medians,
        "summaries": summaries,
        "records": records,
        "integrity": {
            "frozen_model_used": True,
            "model_retrained": False,
            "test_split_accessed": False,
            "original_dataset_modified": False,
            "original_model_modified": False,
            "changes_made_only_to_in_memory_copies": True,
        },
        "limitations": [
            "Replacement values are synthetic sensitivity interventions.",
            "They are not validated physical measurements or a data-cleaning prescription.",
            "Negative timing values may represent source-specific sentinels.",
            "Results describe this validation dataset and frozen model only.",
        ],
    }

    json_path = OUT / "phase8_final_results.json"
    json_path.write_text(json.dumps(report, indent=2))

    # Final human-readable report.
    lines = [
        "# AEGIS-IDS — Phase 8 Final Report",
        "",
        "## Experimental integrity",
        "",
        "- Frozen Phase 3 model.",
        "- Validation split only.",
        "- No retraining.",
        "- No test split access.",
        "- No original dataset or model modifications.",
        "",
        "## Negative-value audit",
        "",
        f"- Validation records: {validation_count:,}",
        f"- Records with at least one negative audited value: {len(affected_rows):,}",
        "",
        "| Feature | Negative values |",
        "|---|---:|",
    ]

    for feature in AUDITED_FEATURES:
        lines.append(
            f"| {feature} | {negative_counts[feature]:,} |"
        )

    lines += [
        "",
        "## Sensitivity experiment",
        "",
        "Only negative values in the eight audited features were replaced. "
        "All other feature values were preserved.",
        "",
        "| Scenario | Correct | Accuracy | Prediction changes | Mean BENIGN probability |",
        "|---|---:|---:|---:|---:|",
    ]

    for name, summary in summaries.items():
        lines.append(
            f"| {name} | {summary['correct']}/{summary['records']} "
            f"| {summary['accuracy']:.6f} "
            f"| {summary['prediction_changes_vs_original']} "
            f"| {summary['mean_benign_probability']:.6f} |"
        )

    lines += [
        "",
        "## Per-class results",
        "",
    ]

    all_labels = sorted(
        set(original_frame["Label"].astype(str).tolist())
    )

    for label in all_labels:
        lines.append(f"### {label}")
        lines.append("")
        lines.append(
            "| Scenario | Records | Correct | Prediction changes vs original |"
        )
        lines.append("|---|---:|---:|---:|")

        for name, summary in summaries.items():
            item = summary["per_class"][label]
            lines.append(
                f"| {name} | {item['records']} | {item['correct']} "
                f"| {item['prediction_changes_vs_original']} |"
            )

        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "This experiment measures how predictions change when negative "
        "values in the audited features are synthetically replaced. "
        "It does not establish that the replacement values are correct, "
        "that the original records are invalid, or that the model "
        "generalizes beyond this dataset.",
        "",
        "Negative timing values may be sentinel values. The experiment "
        "must not be interpreted as proof that all negative values are "
        "corruption.",
        "",
        "## Earlier Phase 8 findings",
        "",
        "- Phase 8.1: Per-class validation performance analysis.",
        "- Phase 8.2: Feature-label mutual information and port association.",
        "- Phase 8.3: Permutation bias-adjusted feature association analysis.",
        "- Phase 8.4.1: Five extreme records were correctly classified.",
        "- Phase 8.4.2: Their predictions were unchanged under zero and "
        "clean-BENIGN-median replacement of three extreme features.",
        "- Phase 8.4.3: Full negative-value sensitivity analysis is reported above.",
        "",
        "## Integrity declaration",
        "",
        "The Phase 3 model was not retrained. The test split was not accessed. "
        "All interventions were applied to in-memory copies of validation "
        "records. Original data and model files were not modified.",
        "",
    ]

    markdown_path = OUT / "PHASE8_FINAL_REPORT.md"
    markdown_path.write_text("\n".join(lines))

    print("\n========== AGGREGATE RESULTS ==========")

    for name, summary in summaries.items():
        print(f"\n{name}")
        print("Correct:", f"{summary['correct']}/{summary['records']}")
        print("Accuracy:", f"{summary['accuracy']:.6f}")
        print(
            "Prediction changes vs original:",
            summary["prediction_changes_vs_original"],
        )
        print(
            "Mean BENIGN probability:",
            f"{summary['mean_benign_probability']:.6f}",
        )

    print("\n========== PHASE 8 COMPLETE ==========")
    print("JSON:", json_path)
    print("Final report:", markdown_path)
    print("Model retrained: No")
    print("Test split accessed: No")
    print("Dataset modified: No")
    print("Runtime:", f"{time.time() - started:.2f} seconds")


if __name__ == "__main__":
    main()
