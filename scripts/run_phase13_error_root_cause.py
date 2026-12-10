import json
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT = ROOT / "models/phase13_error_root_cause"
REPORTS = ROOT / "reports"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(exist_ok=True)

SEED = 42
CAP = 5000
CHUNK_SIZE = 10000

TARGETS = [
    ("BENIGN", "Bot"),
    ("BENIGN", "DoS Hulk"),
    ("Web Attack - Brute Force", "Web Attack - XSS"),
    ("Web Attack - XSS", "Web Attack - Brute Force"),
    ("PortScan", "BENIGN"),
]

random.seed(SEED)
rng = np.random.default_rng(SEED)
started = time.time()

print("Loading frozen Phase 3 model...")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
processor = bundle["preprocessor"]
classes = list(bundle["classes"])
feature_names = list(processor.feature_names)

print("Features:", len(feature_names))
print("Classes:", len(classes))

# Cohort definitions: actual class -> predicted class.
cohort_names = {}
for actual, predicted in TARGETS:
    cohort_names[(actual, predicted)] = f"error::{actual}::{predicted}"
    cohort_names[(actual, actual)] = f"correct::{actual}"

reservoirs = {
    name: {"rows": [], "seen": 0}
    for name in set(cohort_names.values())
}

def reservoir_add(name, row):
    state = reservoirs[name]
    state["seen"] += 1
    rows = state["rows"]

    if len(rows) < CAP:
        rows.append(row)
        return

    index = int(rng.integers(0, state["seen"]))
    if index < CAP:
        rows[index] = row

print("\nStreaming validation split...")

for chunk_number, chunk in enumerate(
    __import__(
        "ml.evaluation.dataset_loader",
        fromlist=["iter_split_chunks"]
    ).iter_split_chunks("validation", chunk_size=CHUNK_SIZE),
    start=1,
):
    if "Label" not in chunk.columns:
        raise RuntimeError("Validation chunk has no Label column.")

    y = chunk["Label"].astype(str).to_numpy()
    X = chunk.drop(columns=["Label"]).copy()
    X = X.reindex(columns=feature_names)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    transformed = processor.transform(X)
    probabilities = model.predict_proba(transformed)
    predictions = np.asarray(classes)[np.argmax(probabilities, axis=1)]

    # Collect each error cohort independently.
    for actual, predicted in TARGETS:
        error_mask = (y == actual) & (predictions == predicted)
        error_name = cohort_names[(actual, predicted)]

        for row in X.loc[error_mask].to_numpy(dtype=np.float64):
            reservoir_add(error_name, row)

    # Collect each correct-class cohort exactly once.
    correct_actual_classes = sorted({actual for actual, _ in TARGETS})

    for actual in correct_actual_classes:
        correct_mask = (y == actual) & (predictions == actual)
        correct_name = cohort_names[(actual, actual)]

        for row in X.loc[correct_mask].to_numpy(dtype=np.float64):
            reservoir_add(correct_name, row)

    if chunk_number % 10 == 0:
        print(f"Processed {chunk_number * CHUNK_SIZE:,} validation rows...")

print("\nComputing feature-level statistics...")

def describe(values):
    values = np.asarray(values, dtype=np.float64)
    missing = ~np.isfinite(values)
    valid = values[~missing]

    if len(valid) == 0:
        return {
            "count": 0,
            "missing_rate": float(missing.mean()) if len(values) else None,
            "median": None,
            "q25": None,
            "q75": None,
            "mean": None,
            "std": None,
        }

    return {
        "count": int(len(valid)),
        "missing_rate": float(missing.mean()),
        "median": float(np.median(valid)),
        "q25": float(np.quantile(valid, 0.25)),
        "q75": float(np.quantile(valid, 0.75)),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
    }

def safe_ratio(a, b):
    if a is None or b is None:
        return None
    denominator = max(abs(a), abs(b), 1e-12)
    return float((a - b) / denominator)

results = []
cohort_summary = {}

for (actual, predicted), error_name in cohort_names.items():
    pass

for actual, predicted in TARGETS:
    error_name = cohort_names[(actual, predicted)]
    correct_name = cohort_names[(actual, actual)]

    error_rows = reservoirs[error_name]["rows"]
    correct_rows = reservoirs[correct_name]["rows"]

    cohort_summary[f"{actual} -> {predicted}"] = {
        "error_population": reservoirs[error_name]["seen"],
        "error_sample": len(error_rows),
        "correct_population": reservoirs[correct_name]["seen"],
        "correct_sample": len(correct_rows),
    }

    if not error_rows or not correct_rows:
        print(f"WARNING: insufficient samples for {actual} -> {predicted}")
        continue

    errors_array = np.asarray(error_rows, dtype=np.float64)
    correct_array = np.asarray(correct_rows, dtype=np.float64)

    for index, feature in enumerate(feature_names):
        e = describe(errors_array[:, index])
        c = describe(correct_array[:, index])

        median_diff = None
        pooled_iqr = None
        effect = None

        if e["median"] is not None and c["median"] is not None:
            median_diff = e["median"] - c["median"]

        if all(v is not None for v in (
            e["q25"], e["q75"], c["q25"], c["q75"]
        )):
            pooled_iqr = (
                (e["q75"] - e["q25"]) +
                (c["q75"] - c["q25"])
            ) / 2

            effect = (
                median_diff / max(pooled_iqr, 1e-12)
                if median_diff is not None else None
            )

        results.append({
            "actual_class": actual,
            "predicted_class": predicted,
            "feature": feature,
            "error": e,
            "correct": c,
            "median_difference": median_diff,
            "pooled_iqr": pooled_iqr,
            "robust_effect_size": effect,
            "missing_rate_difference": (
                e["missing_rate"] - c["missing_rate"]
                if e["missing_rate"] is not None
                and c["missing_rate"] is not None
                else None
            ),
        })

        print(
            f"{actual} -> {predicted}: "
            f"{feature}: effect={effect}"
        )

# Sort by absolute robust effect size within each confusion pair.
results.sort(
    key=lambda x: abs(x["robust_effect_size"])
    if x["robust_effect_size"] is not None else -1,
    reverse=True,
)

payload = {
    "phase": "13",
    "purpose": "Validation-only feature-level error investigation",
    "model_status": "frozen",
    "retrained": False,
    "test_split_accessed": False,
    "calibrator_fitted": False,
    "seed": SEED,
    "reservoir_cap_per_cohort": CAP,
    "feature_count": len(feature_names),
    "class_count": len(classes),
    "targets": [
        {"actual": a, "predicted": p}
        for a, p in TARGETS
    ],
    "cohorts": cohort_summary,
    "feature_comparisons": results,
    "elapsed_seconds": round(time.time() - started, 2),
}

json_path = OUTPUT / "feature_comparisons.json"
csv_path = OUTPUT / "feature_comparisons.csv"
json_path.write_text(json.dumps(payload, indent=2, allow_nan=False))

flat = []
for item in results:
    row = {
        "actual_class": item["actual_class"],
        "predicted_class": item["predicted_class"],
        "feature": item["feature"],
        "error_median": item["error"]["median"],
        "correct_median": item["correct"]["median"],
        "median_difference": item["median_difference"],
        "pooled_iqr": item["pooled_iqr"],
        "robust_effect_size": item["robust_effect_size"],
        "error_missing_rate": item["error"]["missing_rate"],
        "correct_missing_rate": item["correct"]["missing_rate"],
        "missing_rate_difference": item["missing_rate_difference"],
        "error_sample_count": item["error"]["count"],
        "correct_sample_count": item["correct"]["count"],
    }
    flat.append(row)

pd.DataFrame(flat).to_csv(csv_path, index=False)

lines = [
    "# Phase 13 — Feature-Level Error Root-Cause Investigation",
    "",
    "## Methodology",
    "",
    "- Frozen Phase 3 model.",
    "- Validation split only.",
    "- No retraining or calibration.",
    "- Test split not accessed.",
    "- All 77 features inspected.",
    f"- Reservoir sampling cap: {CAP:,} rows per cohort.",
    "- Missing values are reported, not silently imputed for profiling.",
    "- Robust effect size is median difference divided by pooled IQR.",
    "- This is descriptive analysis, not causal attribution.",
    "",
    "## Cohort sizes",
    "",
    "| Actual → predicted | Error population | Error sample | Correct population | Correct sample |",
    "|---|---:|---:|---:|---:|",
]

for pair, item in cohort_summary.items():
    lines.append(
        f"| {pair} | {item['error_population']} "
        f"| {item['error_sample']} "
        f"| {item['correct_population']} "
        f"| {item['correct_sample']} |"
    )

lines += ["", "## Largest feature differences", ""]

for actual, predicted in TARGETS:
    subset = [
        x for x in results
        if x["actual_class"] == actual
        and x["predicted_class"] == predicted
    ]
    subset.sort(
        key=lambda x: abs(x["robust_effect_size"])
        if x["robust_effect_size"] is not None else -1,
        reverse=True,
    )

    lines += [
        f"### {actual} → {predicted}",
        "",
        "| Feature | Error median | Correct median | Median difference | Robust effect | Missing-rate difference |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for item in subset[:15]:
        def fmt(value):
            return "N/A" if value is None else f"{value:.6g}"

        lines.append(
            f"| {item['feature']} "
            f"| {fmt(item['error']['median'])} "
            f"| {fmt(item['correct']['median'])} "
            f"| {fmt(item['median_difference'])} "
            f"| {fmt(item['robust_effect_size'])} "
            f"| {fmt(item['missing_rate_difference'])} |"
        )

lines += [
    "",
    "## Interpretation limitations",
    "",
    "- Feature differences do not establish causality.",
    "- Correlated features can produce overlapping explanations.",
    "- CIC-IDS2017 patterns may reflect dataset collection artifacts.",
    "- Reservoir samples are capped and do not replace population-level tests.",
    "- Large robust effects should be investigated, not automatically removed.",
    "",
    "## Integrity",
    "",
    "- Model retrained: No",
    "- Model modified: No",
    "- Calibration fitted: No",
    "- Test split accessed: No",
    "",
    f"Elapsed seconds: {payload['elapsed_seconds']}",
]

report_path = REPORTS / "phase13_error_root_cause.md"
report_path.write_text("\n".join(lines) + "\n")

print("\n" + "=" * 70)
print("PHASE 13 COMPLETE")
print("=" * 70)
print("Features:", len(feature_names))
print("Comparisons:", len(results))
print("Model retrained: False")
print("Test split accessed: False")
print("JSON:", json_path)
print("CSV:", csv_path)
print("REPORT:", report_path)
print("Elapsed:", payload["elapsed_seconds"], "seconds")
