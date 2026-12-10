import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = (
    ROOT
    / "models/phase12_2_predicted_class_calibration"
    / "predicted_class_calibration.json"
)

data = json.loads(RESULTS.read_text())
classes = data["classes"]
results = data["per_predicted_class"]

print("========== FALSE POSITIVE / FALSE NEGATIVE ANALYSIS ==========")

for label in [
    "Bot",
    "Web Attack - XSS",
    "Web Attack - Brute Force",
    "DoS Slowhttptest",
    "PortScan",
]:
    item = results[label]

    print(f"\n{label}")
    print("Predicted count:", item["predicted_count"])
    print("True support:", item["true_support"])
    print("Correct predictions:", item["correct_predictions"])
    print("False positives:", item["false_positives"])
    print("False negatives:", item["false_negatives"])
    print("Precision:", item["precision"])
    print("Mean confidence:", item["mean_confidence"])

print("\n========== CLASS SUPPORT ==========")

for label in classes:
    item = results[label]
    print(
        f"{label:30s} "
        f"true_support={item['true_support']:8d} "
        f"predicted={item['predicted_count']:8d} "
        f"FP={item['false_positives']:7d} "
        f"FN={item['false_negatives']:7d}"
    )

print("\n========== RELIABILITY BIN DETAIL ==========")

for label in ["Bot", "Web Attack - XSS", "Web Attack - Brute Force"]:
    item = results[label]

    print(f"\n{label}")

    for row in item["reliability_bins"]:
        print(
            f"  {row['lower']:.2f}-{row['upper']:.2f} "
            f"n={row['count']:6d} "
            f"confidence={row['mean_confidence']:.5f} "
            f"accuracy={row['accuracy']:.5f} "
            f"gap={row['gap']:.5f}"
        )

print("\n========== INTEGRITY ==========")
print("Records:", data["records"])
print("Accuracy:", data["accuracy"])
print("Frozen model:", data["model_status"])
print("Calibrator fitted:", data["calibrator_fitted"])
print("Retrained:", data["retrained"])
print("Test split accessed:", data["test_split_accessed"])
