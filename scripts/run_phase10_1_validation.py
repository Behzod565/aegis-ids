import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
OUTPUT_DIR = ROOT / "models/phase10_1_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import joblib

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
preprocessor = bundle["preprocessor"]
classes = list(bundle["classes"])
feature_names = list(preprocessor.feature_names)

if len(feature_names) != 77:
    raise RuntimeError(f"Expected 77 features, found {len(feature_names)}")

if len(classes) != 15:
    raise RuntimeError(f"Expected 15 classes, found {len(classes)}")

print("Extracting one real validation record...")

sample = None

for chunk in iter_split_chunks("validation", chunk_size=5000):
    if not chunk.empty:
        sample = chunk.iloc[[0]].copy()
        break

if sample is None:
    raise RuntimeError("No validation records found.")

actual_label = str(sample["Label"].iloc[0]).strip()
features = sample.drop(columns=["Label"])

if list(features.columns) != feature_names:
    missing = sorted(set(feature_names) - set(features.columns))
    extra = sorted(set(features.columns) - set(feature_names))
    raise RuntimeError(
        f"Feature schema mismatch. Missing={missing}, Extra={extra}"
    )

features = features.apply(pd.to_numeric, errors="coerce")
features = features.replace([np.inf, -np.inf], np.nan)

transformed = preprocessor.transform(features)

prediction = str(model.predict(transformed)[0])
probabilities = model.predict_proba(transformed)[0]

top_indices = np.argsort(probabilities)[::-1][:5]

result = {
    "evaluation_split": "validation",
    "actual_label": actual_label,
    "predicted_label": prediction,
    "correct": prediction == actual_label,
    "confidence": float(np.max(probabilities)),
    "confidence_percent": round(float(np.max(probabilities)) * 100, 4),
    "top_predictions": [
        {
            "class": str(classes[index]),
            "probability": float(probabilities[index]),
            "probability_percent": round(
                float(probabilities[index]) * 100, 4
            ),
        }
        for index in top_indices
    ],
    "feature_count": len(feature_names),
    "model": "phase3_hist_gradient",
    "model_status": "frozen",
    "test_split_accessed": False,
    "limitations": (
        "One validation record only. This is an integration smoke test, "
        "not a performance estimate or evidence of external generalization."
    ),
}

output_path = OUTPUT_DIR / "validation_result.json"
output_path.write_text(json.dumps(result, indent=2) + "\n")

print("\n========== PHASE 10.1 VALIDATION ==========")
print(json.dumps(result, indent=2))
print(f"\nSaved: {output_path}")
