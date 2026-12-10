from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mutual_info_score

from ml.evaluation.dataset_loader import iter_split_chunks


OUTPUT = ROOT / "models/phase8_3_bias_adjusted"

CHUNK_SIZE = 10_000
SAMPLE_SIZE = 100_000
N_BINS = 10
N_PERMUTATIONS = 999
RANDOM_STATE = 42
PORT_FEATURE = "Destination Port"


def save_json(filename: str, payload: dict) -> None:
    path = OUTPUT / filename
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("Saved:", path)


def discretize_numeric(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)

    result = np.zeros(len(values), dtype=np.int32)

    if valid.any():
        edges = np.unique(
            np.quantile(
                values[valid],
                np.linspace(0, 1, N_BINS + 1),
            )
        )

        if len(edges) > 1:
            result[valid] = np.digitize(
                values[valid],
                edges[1:-1],
                right=True,
            )

    result[~valid] = N_BINS + 1
    return result


def categorical_codes(values: np.ndarray) -> np.ndarray:
    series = pd.Series(values, dtype="object")
    series = series.where(series.notna(), "__MISSING__")
    codes, _ = pd.factorize(series, sort=True)
    return codes.astype(np.int32)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate correction."""
    p_values = np.asarray(p_values, dtype=np.float64)
    n = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted = sorted_p * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty(n, dtype=np.float64)
    result[order] = adjusted
    return result


def main() -> None:
    started = time.time()
    rng = np.random.default_rng(RANDOM_STATE)

    print("Phase 8.3: Bias-Adjusted Feature Association")
    print("Split: validation only")
    print("Training: not performed")
    print("Test split: not accessed")

    # ---------------------------------------------------------
    # 1. Load a deterministic validation sample.
    # ---------------------------------------------------------
    chunks = []
    total_seen = 0

    for chunk_number, chunk in enumerate(
        iter_split_chunks("validation", chunk_size=CHUNK_SIZE),
        start=1,
    ):
        chunks.append(chunk)
        total_seen += len(chunk)

        print(
            f"Loaded chunk {chunk_number} | "
            f"records: {total_seen:,}"
        )

    if not chunks:
        raise RuntimeError("No validation records found.")

    data = pd.concat(chunks, ignore_index=True)
    del chunks

    if "Label" not in data.columns:
        raise RuntimeError("Label column missing.")

    labels_all = (
        data["Label"]
        .astype("string")
        .str.strip()
        .astype(str)
        .to_numpy()
    )

    features_all = data.drop(columns=["Label"])

    if len(features_all.columns) != 77:
        raise RuntimeError("Expected 77 features.")

    sample_size = min(SAMPLE_SIZE, len(data))

    # Uniform sample without replacement.
    sample_indices = np.sort(
        rng.choice(
            len(data),
            size=sample_size,
            replace=False,
        )
    )

    labels = labels_all[sample_indices]
    features = features_all.iloc[sample_indices]

    del data, labels_all, features_all

    label_codes, label_names = pd.factorize(
        labels,
        sort=True,
    )

    if len(label_names) != 15:
        print("Warning: expected 15 classes; found", len(label_names))

    print("\nSample records:", sample_size)
    print("Classes:", len(label_names))
    print("Features:", len(features.columns))

    # ---------------------------------------------------------
    # 2. Encode all features consistently.
    # ---------------------------------------------------------
    feature_codes = {}

    for name in features.columns:
        values = pd.to_numeric(
            features[name],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        values[~np.isfinite(values)] = np.nan

        if name == PORT_FEATURE:
            strings = (
                pd.Series(values)
                .round()
                .astype("Int64")
                .astype("string")
                .fillna("__MISSING__")
                .to_numpy(dtype=object)
            )
            codes = categorical_codes(strings)
        else:
            codes = discretize_numeric(values)

        feature_codes[name] = codes

    if PORT_FEATURE not in feature_codes:
        raise RuntimeError("Destination Port missing.")

    # ---------------------------------------------------------
    # 3. Observed MI for every feature.
    # ---------------------------------------------------------
    observed = {}

    print("\nCalculating observed mutual information...")

    for index, (name, codes) in enumerate(
        feature_codes.items(),
        start=1,
    ):
        observed[name] = float(
            mutual_info_score(label_codes, codes) / np.log(2)
        )

        print(
            f"[{index:02d}/77] {name}: "
            f"{observed[name]:.6f} bits"
        )

    # ---------------------------------------------------------
    # 4. Shared permutation null distributions.
    # ---------------------------------------------------------
    feature_names = list(feature_codes)
    null_values = {
        name: np.empty(N_PERMUTATIONS, dtype=np.float64)
        for name in feature_names
    }

    print("\nRunning shared-label permutation tests...")

    for iteration in range(N_PERMUTATIONS):
        shuffled_labels = rng.permutation(label_codes)

        for name in feature_names:
            null_values[name][iteration] = (
                mutual_info_score(
                    shuffled_labels,
                    feature_codes[name],
                ) / np.log(2)
            )

        if (iteration + 1) % 25 == 0:
            print(
                f"Permutation "
                f"{iteration + 1}/{N_PERMUTATIONS}"
            )

    # ---------------------------------------------------------
    # 5. Bias adjustment and significance.
    # ---------------------------------------------------------
    results = []

    for name in feature_names:
        null = null_values[name]
        observed_mi = observed[name]

        null_mean = float(null.mean())
        null_std = float(null.std(ddof=1))

        adjusted_mi = observed_mi - null_mean

        p_value = (
            1 + int(np.sum(null >= observed_mi))
        ) / (N_PERMUTATIONS + 1)

        standardized_effect = (
            float((observed_mi - null_mean) / null_std)
            if null_std > 0
            else None
        )

        results.append({
            "feature": name,
            "observed_mi_bits": observed_mi,
            "null_mean_bits": null_mean,
            "null_std_bits": null_std,
            "bias_adjusted_mi_bits": float(adjusted_mi),
            "standardized_effect": standardized_effect,
            "empirical_p_value": float(p_value),
            "null_95th_percentile_bits": float(
                np.quantile(null, 0.95)
            ),
            "null_99th_percentile_bits": float(
                np.quantile(null, 0.99)
            ),
            "unique_categories": int(
                len(np.unique(feature_codes[name]))
            ),
        })

    adjusted_p = benjamini_hochberg(
        np.array([
            item["empirical_p_value"]
            for item in results
        ])
    )

    for item, q_value in zip(results, adjusted_p):
        item["benjamini_hochberg_q_value"] = float(q_value)

    results.sort(
        key=lambda item: item["bias_adjusted_mi_bits"],
        reverse=True,
    )

    for rank, item in enumerate(results, start=1):
        item["adjusted_rank"] = rank

    # ---------------------------------------------------------
    # 6. Save reproducible outputs.
    # ---------------------------------------------------------
    OUTPUT.mkdir(parents=True, exist_ok=True)

    save_json(
        "observed_mutual_information.json",
        {
            "sample_size": sample_size,
            "features": [
                {
                    "feature": name,
                    "observed_mi_bits": observed[name],
                }
                for name in feature_names
            ],
        },
    )

    save_json(
        "permutation_null_distributions.json",
        {
            "sample_size": sample_size,
            "permutations": N_PERMUTATIONS,
            "random_state": RANDOM_STATE,
            "shared_label_permutations": True,
            "features": {
                name: {
                    "null_mean_bits": float(
                        null_values[name].mean()
                    ),
                    "null_std_bits": float(
                        null_values[name].std(ddof=1)
                    ),
                    "null_values_bits": (
                        null_values[name].tolist()
                    ),
                }
                for name in feature_names
            },
        },
    )

    save_json(
        "bias_adjusted_feature_ranking.json",
        {
            "sample_size": sample_size,
            "method": "Observed MI minus permutation-null mean",
            "features": results,
        },
    )

    save_json(
        "significance_tests.json",
        {
            "permutations": N_PERMUTATIONS,
            "correction": "Benjamini-Hochberg",
            "features": [
                {
                    "feature": item["feature"],
                    "p_value": item["empirical_p_value"],
                    "q_value": item["benjamini_hochberg_q_value"],
                    "significant_at_0_05": (
                        item["benjamini_hochberg_q_value"] < 0.05
                    ),
                }
                for item in results
            ],
        },
    )

    metadata = {
        "experiment": "Phase 8.3 Bias-Adjusted Feature Association",
        "evaluation_split": "validation",
        "training_performed": False,
        "test_split_accessed": False,
        "validation_records_seen": total_seen,
        "sample_size": sample_size,
        "feature_count": len(feature_names),
        "class_count": len(label_names),
        "numeric_bins": N_BINS,
        "permutations": N_PERMUTATIONS,
        "shared_label_permutations": True,
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": float(time.time() - started),
    }

    save_json("run_metadata.json", metadata)

    # ---------------------------------------------------------
    # 7. Generate report.
    # ---------------------------------------------------------
    port_result = next(
        item for item in results
        if item["feature"] == PORT_FEATURE
    )

    lines = [
        "# Phase 8.3 — Bias-Adjusted Feature Association",
        "",
        "## Methodology",
        "",
        f"- Validation sample: {sample_size:,}",
        f"- Features: {len(feature_names)}",
        f"- Permutations: {N_PERMUTATIONS}",
        "- Shared shuffled labels across all features.",
        "- No model training or test-set access.",
        "",
        "## Adjusted feature ranking",
        "",
        "| Rank | Feature | Observed MI | Null mean | Adjusted MI | p | q |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]

    for item in results[:20]:
        lines.append(
            f"| {item['adjusted_rank']} | {item['feature']} "
            f"| {item['observed_mi_bits']:.5f} "
            f"| {item['null_mean_bits']:.5f} "
            f"| {item['bias_adjusted_mi_bits']:.5f} "
            f"| {item['empirical_p_value']:.4f} "
            f"| {item['benjamini_hochberg_q_value']:.4f} |"
        )

    lines.extend([
        "",
        "## Destination Port",
        "",
        f"- Adjusted rank: {port_result['adjusted_rank']}/77",
        f"- Observed MI: {port_result['observed_mi_bits']:.6f} bits",
        f"- Null mean: {port_result['null_mean_bits']:.6f} bits",
        f"- Adjusted MI: {port_result['bias_adjusted_mi_bits']:.6f} bits",
        f"- Empirical p-value: {port_result['empirical_p_value']:.6f}",
        f"- BH q-value: {port_result['benjamini_hochberg_q_value']:.6f}",
        "",
        "## Limitations",
        "",
        "- MI estimates depend on discretization choices.",
        "- Null correction does not remove all estimator bias.",
        "- Permutations test label independence under the chosen null.",
        "- The sample is drawn from the existing validation split.",
        "- Statistical association does not establish causality.",
        "- Dataset-specific associations may not generalize to other networks.",
        "",
    ])

    report = OUTPUT / "phase8_3_analysis.md"
    report.write_text("\n".join(lines))
    print("Saved:", report)

    print("\n========== ADJUSTED TOP 15 ==========")

    for item in results[:15]:
        print(
            f'{item["adjusted_rank"]:2}. '
            f'{item["feature"]:<35} '
            f'adjusted_MI={item["bias_adjusted_mi_bits"]:.6f} '
            f'q={item["benjamini_hochberg_q_value"]:.4f}'
        )

    print("\n========== DESTINATION PORT ==========")
    print(json.dumps(port_result, indent=2))

    print("\nElapsed seconds:", f"{time.time() - started:.2f}")


if __name__ == "__main__":
    main()
