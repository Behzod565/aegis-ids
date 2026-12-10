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
OUTPUT = ROOT / "models/phase11_2_reference_sensitivity"
REPORT = ROOT / "reports/phase11_2_reference_sensitivity.md"

CAP = 10
RESERVOIR_SIZE = 100_000
CHUNK_SIZE = 50_000
SEED = 42
MEDIAN_SEED = 20261210
TOP_K = 10


def training_medians(features):
    rng = np.random.default_rng(MEDIAN_SEED)
    reservoir = np.empty(
        (RESERVOIR_SIZE, len(features)), dtype=np.float64
    )
    filled = 0
    seen = 0

    for chunk in iter_split_chunks("train", chunk_size=CHUNK_SIZE):
        frame = chunk.drop(columns=["Label"])
        if frame.columns.tolist() != features:
            raise ValueError("Training feature order mismatch")

        values = frame.to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan

        for row in values:
            seen += 1
            if filled < RESERVOIR_SIZE:
                reservoir[filled] = row
                filled += 1
            else:
                j = rng.integers(0, seen)
                if j < RESERVOIR_SIZE:
                    reservoir[j] = row

        if seen % 500_000 < len(values):
            print(f"Training rows scanned: {seen:,}")

    medians = np.nanmedian(reservoir[:filled], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("Non-finite training median")
    return medians, seen, filled


def validation_samples(classes, features):
    reservoirs = {c: [] for c in classes}
    seen = {c: 0 for c in classes}
    rngs = {
        c: np.random.default_rng(SEED + i)
        for i, c in enumerate(classes)
    }

    for chunk in iter_split_chunks(
        "validation", chunk_size=CHUNK_SIZE
    ):
        labels = (
            chunk["Label"].astype("string").str.strip().astype(str).to_numpy()
        )
        frame = chunk.drop(columns=["Label"])
        if frame.columns.tolist() != features:
            raise ValueError("Validation feature order mismatch")

        values = frame.to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan

        for c in classes:
            for idx in np.flatnonzero(labels == c):
                seen[c] += 1
                n = seen[c]
                if n <= CAP:
                    reservoirs[c].append(values[idx].copy())
                else:
                    j = rngs[c].integers(0, n)
                    if j < CAP:
                        reservoirs[c][j] = values[idx].copy()

    samples = [
        {"actual_label": c, "features": row}
        for c in classes
        for row in reservoirs[c]
    ]
    return samples, seen


def explain(model, processor, features, record, sample_id, means, medians):
    raw = record["features"]
    frame = pd.DataFrame([raw], columns=features)
    original = model.predict_proba(processor.transform(frame))[0]
    class_idx = int(np.argmax(original))
    confidence = float(original[class_idx])
    count = len(features)
    indices = np.arange(count)

    changes = {}
    for name, reference in (
        ("mean", means),
        ("median", medians),
    ):
        altered = np.repeat(raw.reshape(1, -1), count, axis=0)
        altered[indices, indices] = reference
        altered_frame = pd.DataFrame(altered, columns=features)
        probabilities = model.predict_proba(
            processor.transform(altered_frame)
        )[:, class_idx]
        changes[name] = confidence - probabilities

    mean_abs = np.abs(changes["mean"])
    median_abs = np.abs(changes["median"])

    mean_order = np.argsort(-mean_abs)
    median_order = np.argsort(-median_abs)

    mean_ranks = pd.Series(-mean_abs).rank(method="average").to_numpy()
    median_ranks = pd.Series(-median_abs).rank(method="average").to_numpy()

    correlation = (
        float(np.corrcoef(mean_ranks, median_ranks)[0, 1])
        if np.std(mean_ranks) and np.std(median_ranks)
        else None
    )

    mean_top = set(mean_order[:TOP_K])
    median_top = set(median_order[:TOP_K])

    feature_rows = [
        {
            "feature": features[i],
            "mean_probability_change": float(changes["mean"][i]),
            "median_probability_change": float(changes["median"][i]),
            "mean_absolute_sensitivity": float(mean_abs[i]),
            "median_absolute_sensitivity": float(median_abs[i]),
            "mean_rank": float(mean_ranks[i]),
            "median_rank": float(median_ranks[i]),
        }
        for i in range(count)
    ]

    return {
        "sample_id": sample_id,
        "actual_label": record["actual_label"],
        "predicted_label": str(model.classes_[class_idx]),
        "correct_prediction": (
            str(model.classes_[class_idx]) == record["actual_label"]
        ),
        "confidence": confidence,
        "spearman_rank_correlation": correlation,
        "top1_agreement": bool(mean_order[0] == median_order[0]),
        "top10_overlap_fraction": len(mean_top & median_top) / TOP_K,
        "top10_jaccard": (
            len(mean_top & median_top) / len(mean_top | median_top)
        ),
        "mean_top_features": [features[i] for i in mean_order[:TOP_K]],
        "median_top_features": [features[i] for i in median_order[:TOP_K]],
        "features": feature_rows,
    }


def main():
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    processor = bundle["preprocessor"]
    features = list(processor.feature_names)
    classes = [str(c) for c in model.classes_]
    means = np.asarray(processor.means, dtype=np.float64)

    print("Estimating training-only medians...")
    medians, training_count, reservoir_count = training_medians(features)

    print("\nCollecting validation examples...")
    samples, validation_seen = validation_samples(classes, features)
    if not samples:
        raise RuntimeError("No validation samples")

    print("Validation samples:", len(samples))
    explanations = []

    for i, record in enumerate(samples, 1):
        explanations.append(
            explain(
                model, processor, features, record, i, means, medians
            )
        )
        if i % 10 == 0 or i == len(samples):
            print(f"Explained {i}/{len(samples)}")

    correlations = [
        x["spearman_rank_correlation"]
        for x in explanations
        if x["spearman_rank_correlation"] is not None
    ]

    top1 = float(np.mean([x["top1_agreement"] for x in explanations]))
    overlap = float(np.mean([
        x["top10_overlap_fraction"] for x in explanations
    ]))
    jaccard = float(np.mean([
        x["top10_jaccard"] for x in explanations
    ]))
    correct = sum(x["correct_prediction"] for x in explanations)

    mean_aggregate = []
    median_aggregate = []

    for i, feature in enumerate(features):
        mean_aggregate.append({
            "feature": feature,
            "average_absolute_sensitivity": float(np.mean([
                x["features"][i]["mean_absolute_sensitivity"]
                for x in explanations
            ])),
        })
        median_aggregate.append({
            "feature": feature,
            "average_absolute_sensitivity": float(np.mean([
                x["features"][i]["median_absolute_sensitivity"]
                for x in explanations
            ])),
        })

    mean_aggregate.sort(
        key=lambda x: x["average_absolute_sensitivity"], reverse=True
    )
    median_aggregate.sort(
        key=lambda x: x["average_absolute_sensitivity"], reverse=True
    )

    result = {
        "experiment": "Phase 11.2 reference sensitivity comparison",
        "model": type(model).__name__,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "training_reference_split": "train",
        "evaluation_split": "validation",
        "test_split_accessed": False,
        "retraining_performed": False,
        "training_records_scanned": training_count,
        "median_reservoir_size": reservoir_count,
        "median_seed": MEDIAN_SEED,
        "sample_count": len(explanations),
        "feature_count": len(features),
        "class_count": len(classes),
        "classes": classes,
        "correct_predictions": correct,
        "sample_accuracy": correct / len(explanations),
        "mean_spearman_rank_correlation": (
            float(np.mean(correlations)) if correlations else None
        ),
        "median_spearman_rank_correlation": (
            float(np.median(correlations)) if correlations else None
        ),
        "top1_agreement_fraction": top1,
        "top10_overlap_fraction": overlap,
        "top10_jaccard": jaccard,
        "validation_class_sample_counts": {
            c: min(validation_seen[c], CAP) for c in classes
        },
        "mean_reference_feature_ranking": mean_aggregate,
        "median_reference_feature_ranking": median_aggregate,
        "explanations": explanations,
        "limitations": [
            "Training medians are estimated from a uniform reservoir.",
            "One-feature replacement can create unrealistic correlated-feature combinations.",
            "Probability changes are sensitivity measures, not causal effects or additive attributions.",
            "Validation sample is class-balanced, not a natural-prevalence estimate.",
            "No test records were accessed.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }

    json_path = OUTPUT / "reference_comparison.json"
    csv_path = OUTPUT / "reference_comparison.csv"
    json_path.write_text(json.dumps(result, indent=2))

    rows = []
    for explanation in explanations:
        for feature in explanation["features"]:
            rows.append({
                "sample_id": explanation["sample_id"],
                "actual_label": explanation["actual_label"],
                "predicted_label": explanation["predicted_label"],
                "correct_prediction": explanation["correct_prediction"],
                **feature,
            })
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = [
        "# Phase 11.2 — Reference Sensitivity Analysis",
        "",
        f"- Model: {type(model).__name__}",
        f"- Training records scanned: {training_count:,}",
        f"- Median reservoir: {reservoir_count:,}",
        f"- Validation samples: {len(explanations)}",
        f"- Accuracy on explanation sample: {result['sample_accuracy']:.6f}",
        f"- Mean Spearman: {result['mean_spearman_rank_correlation']}",
        f"- Median Spearman: {result['median_spearman_rank_correlation']}",
        f"- Top-1 agreement: {top1:.4f}",
        f"- Top-10 overlap: {overlap:.4f}",
        f"- Top-10 Jaccard: {jaccard:.4f}",
        "- Test split accessed: No",
        "- Retraining: No",
        "",
        "## Top 15 mean-reference features",
        "",
    ]
    report += [
        f"{i}. {x['feature']}: {x['average_absolute_sensitivity']:.8f}"
        for i, x in enumerate(mean_aggregate[:15], 1)
    ]
    report += ["", "## Top 15 median-reference features", ""]
    report += [
        f"{i}. {x['feature']}: {x['average_absolute_sensitivity']:.8f}"
        for i, x in enumerate(median_aggregate[:15], 1)
    ]
    report += [
        "",
        "## Interpretation",
        "",
        "Rank agreement measures robustness to the two training-derived "
        "reference choices. This experiment does not establish causality "
        "or model correctness. Medians are estimated from a finite "
        "training reservoir; correlated features may produce unrealistic "
        "synthetic combinations.",
    ]
    REPORT.write_text("\n".join(report) + "\n")

    print("\n========== PHASE 11.2 RESULTS ==========")
    print("Accuracy:", result["sample_accuracy"])
    print("Mean Spearman:", result["mean_spearman_rank_correlation"])
    print("Median Spearman:", result["median_spearman_rank_correlation"])
    print("Top-1 agreement:", top1)
    print("Top-10 overlap:", overlap)
    print("Top-10 Jaccard:", jaccard)
    print("Test split accessed: False")
    print("Saved:", json_path)
    print("Saved:", csv_path)
    print("Saved:", REPORT)


if __name__ == "__main__":
    main()
