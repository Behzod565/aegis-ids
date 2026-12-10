import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.evaluation.dataset_loader import iter_split_chunks


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"

OUTPUT = ROOT / "models/phase11_local_explanations"
REPORTS = ROOT / "reports"

CAP_PER_CLASS = 10
CHUNK_SIZE = 50_000
SEED = 42
TOP_K = 10


def collect_validation_samples(classes, feature_names):
    reservoirs = {c: [] for c in classes}
    seen = {c: 0 for c in classes}

    rngs = {
        c: np.random.default_rng(SEED + i)
        for i, c in enumerate(classes)
    }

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

        if features.columns.tolist() != feature_names:
            raise ValueError("Validation feature order mismatch.")

        raw = features.to_numpy(dtype=np.float64, copy=True)
        raw[~np.isfinite(raw)] = np.nan

        for class_name in classes:
            indices = np.flatnonzero(labels == class_name)

            for index in indices:
                seen[class_name] += 1
                n = seen[class_name]

                if n <= CAP_PER_CLASS:
                    reservoirs[class_name].append(raw[index].copy())
                else:
                    j = rngs[class_name].integers(0, n)

                    if j < CAP_PER_CLASS:
                        reservoirs[class_name][j] = raw[index].copy()

    samples = []

    for class_name in classes:
        for row in reservoirs[class_name]:
            samples.append({
                "actual_label": class_name,
                "features": row,
            })

    return samples, seen


def explain_record(
    model,
    processor,
    feature_names,
    reference_values,
    record,
    sample_id,
):
    raw = record["features"]

    original_frame = pd.DataFrame(
        [raw],
        columns=feature_names,
    )

    original_transformed = processor.transform(original_frame)
    original_probabilities = model.predict_proba(original_transformed)[0]

    predicted_index = int(np.argmax(original_probabilities))
    predicted_class = str(model.classes_[predicted_index])
    original_probability = float(
        original_probabilities[predicted_index]
    )

    count = len(feature_names)

    perturbed = np.repeat(
        raw.reshape(1, -1),
        count,
        axis=0,
    )

    feature_indices = np.arange(count)

    perturbed[feature_indices, feature_indices] = reference_values

    perturbed_frame = pd.DataFrame(
        perturbed,
        columns=feature_names,
    )

    transformed = processor.transform(perturbed_frame)
    perturbed_probabilities = model.predict_proba(transformed)

    deltas = (
        original_probability
        - perturbed_probabilities[:, predicted_index]
    )

    ranking = []

    for i, feature in enumerate(feature_names):
        ranking.append({
            "feature": feature,
            "original_value": (
                float(raw[i]) if np.isfinite(raw[i]) else None
            ),
            "reference_value": float(reference_values[i]),
            "original_class_probability": original_probability,
            "ablated_class_probability": float(
                perturbed_probabilities[i, predicted_index]
            ),
            "probability_change": float(deltas[i]),
        })

    ranking.sort(
        key=lambda item: abs(item["probability_change"]),
        reverse=True,
    )

    positive = sorted(
        ranking,
        key=lambda item: item["probability_change"],
        reverse=True,
    )[:TOP_K]

    negative = sorted(
        ranking,
        key=lambda item: item["probability_change"],
    )[:TOP_K]

    return {
        "sample_id": sample_id,
        "actual_label": record["actual_label"],
        "predicted_label": predicted_class,
        "correct_prediction": (
            predicted_class == record["actual_label"]
        ),
        "confidence": original_probability,
        "feature_count": count,
        "reference": "Training-fitted preprocessing means",
        "top_absolute_sensitivity": ranking[:TOP_K],
        "top_probability_supporting_features": positive,
        "top_probability_opposing_features": negative,
    }


def main():
    started = time.time()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    processor = bundle["preprocessor"]

    classes = [str(c) for c in model.classes_]
    feature_names = list(processor.feature_names)

    reference_values = np.asarray(
        processor.means,
        dtype=np.float64,
    )

    if len(reference_values) != len(feature_names):
        raise ValueError("Reference value count mismatch.")

    if not np.isfinite(reference_values).all():
        raise ValueError("Non-finite reference values.")

    print("Model:", type(model).__name__)
    print("Classes:", len(classes))
    print("Features:", len(feature_names))
    print("Reference: training-fitted feature means")

    print("\nCollecting validation examples...")

    samples, seen = collect_validation_samples(
        classes,
        feature_names,
    )

    print("Total examples:", len(samples))

    for class_name in classes:
        print(
            f"  {class_name}: "
            f"{min(seen[class_name], CAP_PER_CLASS)} sampled "
            f"/ {seen[class_name]} available"
        )

    if not samples:
        raise RuntimeError("No validation samples collected.")

    print("\nGenerating local explanations...")

    explanations = []

    for i, record in enumerate(samples, 1):
        explanation = explain_record(
            model,
            processor,
            feature_names,
            reference_values,
            record,
            i,
        )

        explanations.append(explanation)

        if i % 10 == 0 or i == len(samples):
            print(f"Explained {i}/{len(samples)}")

    correct = sum(
        item["correct_prediction"]
        for item in explanations
    )

    payload = {
        "experiment": "Phase 11 local feature ablation",
        "model": type(model).__name__,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "retraining_performed": False,
        "sample_cap_per_class": CAP_PER_CLASS,
        "sample_count": len(explanations),
        "feature_count": len(feature_names),
        "class_count": len(classes),
        "classes": classes,
        "reference_method": (
            "Training-fitted preprocessing feature means"
        ),
        "explanation_method": (
            "One-feature-at-a-time replacement with reference mean; "
            "change in original predicted-class probability"
        ),
        "correct_predictions": correct,
        "sample_accuracy": correct / len(explanations),
        "seed": SEED,
        "class_sample_counts": {
            c: min(seen[c], CAP_PER_CLASS)
            for c in classes
        },
        "explanations": explanations,
        "limitations": [
            "Probability sensitivity is not causal attribution.",
            "Feature replacement can create unrealistic combinations.",
            "Correlated features can distort individual ablation effects.",
            "Mean reference values may not represent realistic observations.",
            "Results describe sampled validation records only.",
            "Explanations are not guaranteed to be additive.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }

    json_path = OUTPUT / "local_explanations.json"
    json_path.write_text(json.dumps(payload, indent=2))

    rows = []

    for explanation in explanations:
        for item in explanation["top_absolute_sensitivity"]:
            rows.append({
                "sample_id": explanation["sample_id"],
                "actual_label": explanation["actual_label"],
                "predicted_label": explanation["predicted_label"],
                "confidence": explanation["confidence"],
                **item,
            })

    csv_path = OUTPUT / "local_explanations.csv"

    pd.DataFrame(rows).to_csv(
        csv_path,
        index=False,
    )

    lines = [
        "# AEGIS-IDS Phase 11 — Local Feature Ablation",
        "",
        "## Experimental configuration",
        "",
        f"- Model: {type(model).__name__}",
        "- Evaluation split: validation only",
        "- Test split accessed: No",
        "- Model retrained: No",
        f"- Features: {len(feature_names)}",
        f"- Classes: {len(classes)}",
        f"- Examples: {len(explanations)}",
        f"- Maximum examples per class: {CAP_PER_CLASS}",
        "- Reference: training-fitted preprocessing means",
        "- Perturbation: one feature replaced at a time",
        "- Measured quantity: change in original predicted-class probability",
        "",
        "## Results",
        "",
        f"- Correct predictions in sample: {correct}/{len(explanations)}",
        f"- Sample accuracy: {correct / len(explanations):.6f}",
        "",
        "## Method interpretation",
        "",
        "A positive probability change means replacing a feature with "
        "its reference value reduced the original predicted-class "
        "probability. A negative change means the replacement increased "
        "that probability.",
        "",
        "These values measure local prediction sensitivity. They are "
        "not causal effects, SHAP values, or additive feature "
        "contributions.",
        "",
        "## Limitations",
        "",
        "- Feature replacement can create unrealistic feature combinations.",
        "- Correlated features can distort individual ablation effects.",
        "- A training mean may not represent a realistic observation.",
        "- Explanations depend on the chosen reference values.",
        "- Results apply only to the sampled validation observations.",
        "- No test records were accessed.",
        "",
        "## Output files",
        "",
        f"- `{json_path.relative_to(ROOT)}`",
        f"- `{csv_path.relative_to(ROOT)}`",
        "- `reports/phase11_local_explanations.md`",
        "",
    ]

    report_path = REPORTS / "phase11_local_explanations.md"
    report_path.write_text("\n".join(lines))

    print("\n========== PHASE 11 RESULTS ==========")
    print("Examples:", len(explanations))
    print("Correct:", correct)
    print("Sample accuracy:", f"{correct / len(explanations):.6f}")
    print("\nSaved:")
    print(json_path)
    print(csv_path)
    print(report_path)
    print("Test split accessed: NO")
    print("Model retrained: NO")
    print(f"Elapsed: {time.time() - started:.2f}s")


if __name__ == "__main__":
    main()
