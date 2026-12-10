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

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT_DIR = ROOT / "models/phase10_2_batch_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LIMIT = 1000

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
preprocessor = bundle["preprocessor"]
classes = [str(x) for x in bundle["classes"]]
feature_names = list(preprocessor.feature_names)

if len(feature_names) != 77:
    raise RuntimeError(f"Expected 77 features, got {len(feature_names)}")

print(f"Extracting up to {LIMIT} validation records...")

frames = []
count = 0

for chunk in iter_split_chunks("validation", chunk_size=5000):
    remaining = LIMIT - count
    selected = chunk.iloc[:remaining]

    if not selected.empty:
        frames.append(selected)
        count += len(selected)

    if count >= LIMIT:
        break

if count == 0:
    raise RuntimeError("No validation records found.")

data = pd.concat(frames, ignore_index=True)
y_true = data["Label"].astype(str).str.strip().to_numpy()
X = data.drop(columns=["Label"])

if list(X.columns) != feature_names:
    raise RuntimeError("Feature schema/order mismatch.")

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

X_transformed = preprocessor.transform(X)
y_pred = model.predict(X_transformed)
probabilities = model.predict_proba(X_transformed)

accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true, y_pred, labels=classes,
    average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_true, y_pred, labels=classes,
    average="weighted", zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=classes,
    output_dict=True,
    zero_division=0,
)

matrix = confusion_matrix(y_true, y_pred, labels=classes)

results = {
    "phase": "10.2",
    "evaluation_split": "validation",
    "sample_size": len(data),
    "feature_count": len(feature_names),
    "class_count": len(classes),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "mean_max_probability": float(probabilities.max(axis=1).mean()),
    "per_class_metrics": report,
    "confusion_matrix_labels": classes,
    "confusion_matrix": matrix.tolist(),
    "model": "phase3_hist_gradient",
    "model_status": "frozen",
    "test_split_accessed": False,
    "retrained": False,
    "limitations": (
        "First 1000 records yielded by the validation loader; "
        "not a replacement for full validation or held-out test evaluation."
    ),
}

(OUTPUT_DIR / "batch_results.json").write_text(
    json.dumps(results, indent=2) + "\n"
)

pd.DataFrame(
    matrix,
    index=classes,
    columns=classes,
).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

print("\n========== PHASE 10.2 BATCH VALIDATION ==========")
print(f"Records:       {len(data)}")
print(f"Accuracy:      {accuracy:.6f}")
print(f"Macro F1:      {macro_f1:.6f}")
print(f"Weighted F1:   {weighted_f1:.6f}")
print(f"Mean max probability: {probabilities.max(axis=1).mean():.6f}")
print("\nPer-class metrics:")

for label in classes:
    if label in report:
        item = report[label]
        if isinstance(item, dict) and "f1-score" in item:
            print(
                f"{label:30s} "
                f"precision={item['precision']:.4f} "
                f"recall={item['recall']:.4f} "
                f"F1={item['f1-score']:.4f} "
                f"support={int(item['support'])}"
            )

print(f"\nSaved results to: {OUTPUT_DIR}")
