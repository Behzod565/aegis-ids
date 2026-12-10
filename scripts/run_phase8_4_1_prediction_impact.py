from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from pathlib import Path




import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.evaluation.dataset_loader import iter_split_chunks


MODEL_PATH = Path("models/phase3_hist_gradient/model.joblib")

HEADER_FEATURES = [
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
processor = bundle["preprocessor"]

classes = list(model.classes_)
benign_index = classes.index("BENIGN")

print("========== MODEL VERIFICATION ==========")
print("Model:", type(model).__name__)
print("Classes:", len(classes))
print("Preprocessor:", type(processor).__name__)
print("Training/retraining: None")
print("Test split accessed: No")

groups = {
    "extreme": {
        "actual": [],
        "predicted": [],
        "max_confidence": [],
        "benign_probability": [],
    },
    "clean_benign": {
        "actual": [],
        "predicted": [],
        "max_confidence": [],
        "benign_probability": [],
    },
}

predicted_counts = {
    "extreme": Counter(),
    "clean_benign": Counter(),
}

extreme_records = []
validation_position = 0

for chunk in iter_split_chunks("validation", chunk_size=10_000):
    X_raw = chunk.drop(columns=["Label"])
    X = processor.transform(X_raw)

    actual = (
        chunk["Label"]
        .astype("string")
        .str.strip()
        .astype(str)
        .to_numpy()
    )

    numeric = chunk[HEADER_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    extreme_mask = (numeric < -1_000_000).any(axis=1).to_numpy()
    clean_benign_mask = (actual == "BENIGN") & ~extreme_mask

    if not extreme_mask.any() and not clean_benign_mask.any():
        validation_position += len(chunk)
        continue

    predictions = model.predict(X).astype(str)
    probabilities = model.predict_proba(X)

    max_confidence = probabilities.max(axis=1)
    benign_probability = probabilities[:, benign_index]

    for group_name, mask in [
        ("extreme", extreme_mask),
        ("clean_benign", clean_benign_mask),
    ]:
        if not mask.any():
            continue

        group = groups[group_name]

        group["actual"].extend(actual[mask].tolist())
        group["predicted"].extend(predictions[mask].tolist())
        group["max_confidence"].extend(
            max_confidence[mask].tolist()
        )
        group["benign_probability"].extend(
            benign_probability[mask].tolist()
        )

        predicted_counts[group_name].update(
            predictions[mask].tolist()
        )

    for local_index in np.flatnonzero(extreme_mask):
        row = chunk.iloc[local_index]

        extreme_records.append({
            "validation_position": validation_position + int(local_index),
            "actual": actual[local_index],
            "predicted": predictions[local_index],
            "correct": bool(
                actual[local_index] == predictions[local_index]
            ),
            "max_confidence": float(max_confidence[local_index]),
            "benign_probability": float(
                benign_probability[local_index]
            ),
            "features": {
                feature: float(numeric.iloc[local_index][feature])
                for feature in HEADER_FEATURES
            },
        })

    validation_position += len(chunk)


def report_group(name, data):
    actual = np.asarray(data["actual"], dtype=str)
    predicted = np.asarray(data["predicted"], dtype=str)
    confidence = np.asarray(data["max_confidence"], dtype=float)
    benign_prob = np.asarray(data["benign_probability"], dtype=float)

    if len(actual) == 0:
        print(f"\n{name}: No records")
        return

    print(f"\n========== {name.upper()} ==========")
    print("Records:", len(actual))
    print("Correct predictions:", int((actual == predicted).sum()))
    print("Accuracy:", f"{np.mean(actual == predicted):.6f}")
    print("Predicted BENIGN:", int((predicted == "BENIGN").sum()))
    print("Mean maximum confidence:", f"{confidence.mean():.6f}")
    print("Median maximum confidence:", f"{np.median(confidence):.6f}")
    print("Mean BENIGN probability:", f"{benign_prob.mean():.6f}")
    print("Median BENIGN probability:", f"{np.median(benign_prob):.6f}")
    print("Predicted class distribution:", dict(predicted_counts[name]))


report_group("extreme", groups["extreme"])
report_group("clean_benign", groups["clean_benign"])

print("\n========== INDIVIDUAL EXTREME RECORDS ==========")

for record in extreme_records:
    print(json.dumps(record, indent=2))

print("\n========== VALIDATION INTEGRITY ==========")
print("Validation records scanned:", validation_position)
print("Extreme records identified:", len(extreme_records))
print("Expected extreme records: 5")
print("Original model modified: No")
print("Dataset modified: No")
print("Audit complete.")
