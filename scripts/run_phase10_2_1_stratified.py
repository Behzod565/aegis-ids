import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

OUTPUT = ROOT / "models/phase10_2_1_stratified"
OUTPUT.mkdir(parents=True, exist_ok=True)

LIMIT_PER_CLASS = 200
SEED = 42

bundle = joblib.load(ROOT / "models/phase3_hist_gradient/model.joblib")
model = bundle["model"]
preprocessor = bundle["preprocessor"]
classes = [str(x) for x in bundle["classes"]]
feature_names = list(preprocessor.feature_names)

rng = np.random.default_rng(SEED)
reservoir = {label: [] for label in classes}
seen = {label: 0 for label in classes}

print("Scanning validation split for stratified records...")

for chunk in iter_split_chunks("validation", chunk_size=5000):
    for label, group in chunk.groupby("Label", sort=False):
        label = str(label).strip()

        if label not in reservoir:
            continue

        for row in group.to_dict("records"):
            seen[label] += 1
            bucket = reservoir[label]

            if len(bucket) < LIMIT_PER_CLASS:
                bucket.append(row)
            else:
                j = int(rng.integers(0, seen[label]))
                if j < LIMIT_PER_CLASS:
                    bucket[j] = row

print("\nClass availability and sample sizes:")
records = []

for label in classes:
    selected = reservoir[label]
    print(f"{label:30s} available={seen[label]:8d} sampled={len(selected):4d}")
    records.extend(selected)

if not records:
    raise RuntimeError("No validation records sampled.")

data = pd.DataFrame(records)
y_true = data["Label"].astype(str).str.strip().to_numpy()
X = data.drop(columns=["Label"])

if list(X.columns) != feature_names:
    raise RuntimeError("Feature schema/order mismatch.")

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

transformed = preprocessor.transform(X)
y_pred = model.predict(transformed)
probabilities = model.predict_proba(transformed)

report = classification_report(
    y_true,
    y_pred,
    labels=classes,
    output_dict=True,
    zero_division=0,
)

matrix = confusion_matrix(y_true, y_pred, labels=classes)

results = {
    "phase": "10.2.1",
    "evaluation_split": "validation",
    "sampling": "class-stratified reservoir sampling",
    "seed": SEED,
    "target_per_class": LIMIT_PER_CLASS,
    "sample_size": len(data),
    "class_support": {
        label: int((y_true == label).sum()) for label in classes
    },
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "macro_f1": float(f1_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    )),
    "weighted_f1": float(f1_score(
        y_true, y_pred, labels=classes,
        average="weighted", zero_division=0
    )),
    "mean_max_probability": float(probabilities.max(axis=1).mean()),
    "per_class_metrics": report,
    "confusion_matrix_labels": classes,
    "confusion_matrix": matrix.tolist(),
    "model_status": "frozen",
    "retrained": False,
    "test_split_accessed": False,
    "limitations": (
        "Class-balanced validation sample; metrics are not estimates "
        "of natural-prevalence deployment performance."
    ),
}

(OUTPUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
    OUTPUT / "confusion_matrix.csv"
)

print("\n========== STRATIFIED VALIDATION RESULTS ==========")
print("Sample size:", len(data))
print("Accuracy:", round(results["accuracy"], 6))
print("Macro F1:", round(results["macro_f1"], 6))
print("Weighted F1:", round(results["weighted_f1"], 6))
print("\nPer-class results:")

for label in classes:
    item = report[label]
    print(
        f"{label:30s} "
        f"precision={item['precision']:.4f} "
        f"recall={item['recall']:.4f} "
        f"F1={item['f1-score']:.4f} "
        f"support={int(item['support'])}"
    )

print("\nSaved:", OUTPUT)
