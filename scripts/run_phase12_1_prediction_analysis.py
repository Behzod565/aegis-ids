import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "models/phase12_calibration_baseline/calibration_results.json"
OUT = ROOT / "models/phase12_calibration_baseline"

data = json.loads(RESULTS.read_text())

classes = data["class_order"]
rows = data["classwise_reliability_bins"]

print("========== CLASSWISE RELIABILITY ==========")

for label in classes:
    bins = [row for row in rows if row["class"] == label]
    populated = [row for row in bins if row["count"] > 0]

    print(f"\n{label}")

    if not populated:
        print("No populated bins.")
        continue

    for row in populated:
        print(
            f"  {row['lower_bound']:.2f}-{row['upper_bound']:.2f} "
            f"n={row['count']:7d} "
            f"mean_p={row['mean_confidence']:.6f} "
            f"observed={row['accuracy']:.6f} "
            f"gap={row['absolute_gap']:.6f}"
        )

print("\n========== HIGH-CONFIDENCE ERRORS ==========")
bins = data["top_label_reliability_bins"]

for row in bins:
    if row["mean_confidence"] >= 0.90:
        errors = row["count"] * (1 - row["accuracy"])
        print(
            f"confidence={row['mean_confidence']:.6f} "
            f"accuracy={row['accuracy']:.6f} "
            f"approx_errors={errors:.1f} "
            f"records={row['count']}"
        )

print("\n========== SUMMARY ==========")
print("Validation records:", data["records"])
print("Top-label ECE:", data["top_label_ece"])
print("Multiclass Brier:", data["multiclass_brier_score"])
print("Multiclass log loss:", data["multiclass_log_loss"])
print("No calibrator fitted:", not data["calibrator_fitted"])
print("Test split accessed:", data["test_split_accessed"])
