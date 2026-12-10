import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation.dataset_loader import iter_split_chunks

API = "http://127.0.0.1:8000"
OUTPUT = ROOT / "models/phase10_3_api_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(ROOT / "models/phase3_hist_gradient/model.joblib")
model = bundle["model"]
preprocessor = bundle["preprocessor"]
feature_names = list(preprocessor.feature_names)
classes = [str(x) for x in bundle["classes"]]

def request_json(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        API + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())

print("Checking API model information...")
status, info = request_json("/inference/model-info")

if status != 200:
    raise RuntimeError(f"Model-info failed: HTTP {status}")

if info["feature_count"] != 77 or info["class_count"] != 15:
    raise RuntimeError("API model schema does not match expected dimensions.")

if info["feature_names"] != feature_names:
    raise RuntimeError("API and local feature orders differ.")

print("API model info: OK")

# Collect up to three real validation records per class.
target_per_class = 3
samples = {label: [] for label in classes}

print("\nCollecting validation records...")

for chunk in iter_split_chunks("validation", chunk_size=5000):
    for label, group in chunk.groupby("Label", sort=False):
        label = str(label).strip()
        if label not in samples or len(samples[label]) >= target_per_class:
            continue

        remaining = target_per_class - len(samples[label])
        samples[label].extend(
            group.head(remaining).to_dict("records")
        )

    if all(len(samples[label]) >= min(target_per_class, {
        "Heartbleed": 1,
        "Infiltration": 3,
        "Web Attack - Sql Injection": 3,
    }.get(label, target_per_class)) for label in classes):
        break

records = [
    row
    for label in classes
    for row in samples[label]
]

if not records:
    raise RuntimeError("No validation records collected.")

print(f"Collected {len(records)} records across "
      f"{sum(bool(samples[x]) for x in classes)} classes.")

results = []
mismatches = []

for index, record in enumerate(records, start=1):
    actual_label = str(record.pop("Label")).strip()
    features = {
        name: (
            None if pd.isna(record[name])
            else float(record[name])
        )
        for name in feature_names
    }

    # Direct prediction using the frozen model.
    frame = pd.DataFrame([features], columns=feature_names)
    transformed = preprocessor.transform(frame)
    direct_prediction = str(model.predict(transformed)[0])
    direct_probabilities = model.predict_proba(transformed)[0]
    direct_confidence = float(np.max(direct_probabilities))

    # API prediction.
    api_status, api_result = request_json(
        "/inference/predict",
        {"features": features},
    )

    if api_status != 200:
        raise RuntimeError(
            f"Record {index}: API returned HTTP {api_status}: {api_result}"
        )

    same_prediction = api_result["prediction"] == direct_prediction
    same_confidence = abs(
        api_result["confidence"] - direct_confidence
    ) < 1e-9

    item = {
        "record": index,
        "actual_label": actual_label,
        "direct_prediction": direct_prediction,
        "api_prediction": api_result["prediction"],
        "prediction_match": same_prediction,
        "confidence_match": same_confidence,
        "api_confidence": api_result["confidence"],
    }
    results.append(item)

    if not same_prediction or not same_confidence:
        mismatches.append(item)

    print(
        f"[{index:02d}/{len(records)}] "
        f"{actual_label:28s} "
        f"prediction={api_result['prediction']:25s} "
        f"match={same_prediction and same_confidence}"
    )

# Test missing and unexpected feature validation.
valid_features = {
    name: 0.0 for name in feature_names
}

missing_payload = dict(valid_features)
missing_payload.pop(feature_names[0])

extra_payload = dict(valid_features)
extra_payload["unexpected_feature"] = 1.0

missing_status, _ = request_json(
    "/inference/predict", {"features": missing_payload}
)
extra_status, _ = request_json(
    "/inference/predict", {"features": extra_payload}
)

# Test invalid feature type.
invalid_payload = dict(valid_features)
invalid_payload[feature_names[0]] = "not-a-number"

invalid_status, _ = request_json(
    "/inference/predict", {"features": invalid_payload}
)

# Test nullable input.
null_payload = dict(valid_features)
null_payload[feature_names[0]] = None

null_status, null_result = request_json(
    "/inference/predict", {"features": null_payload}
)

checks = {
    "model_info": status == 200,
    "feature_order": info["feature_names"] == feature_names,
    "missing_feature_rejected": missing_status == 422,
    "extra_feature_rejected": extra_status == 422,
    "invalid_type_rejected": invalid_status == 422,
    "null_input_rejected": null_status == 422,
    "prediction_consistency": len(mismatches) == 0,
}

report = {
    "phase": "10.3",
    "evaluation_split": "validation",
    "records_checked": len(records),
    "class_coverage": {
        label: len(samples[label]) for label in classes
    },
    "prediction_mismatches": mismatches,
    "checks": checks,
    "all_checks_passed": all(checks.values()),
    "model": "phase3_hist_gradient",
    "model_status": "frozen",
    "retrained": False,
    "test_split_accessed": False,
    "limitations": (
        "Integration consistency test, not a new model performance estimate. "
        "Records are selected from the beginning of each class's validation "
        "sequence and are not a random performance sample."
    ),
}

(OUTPUT / "api_validation.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n========== PHASE 10.3 API VALIDATION ==========")
for name, passed in checks.items():
    print(f"{name:30s}: {'PASS' if passed else 'FAIL'}")

print(f"\nRecords checked: {len(records)}")
print(f"Prediction mismatches: {len(mismatches)}")
print(f"Saved: {OUTPUT / 'api_validation.json'}")

if not all(checks.values()):
    sys.exit(1)
