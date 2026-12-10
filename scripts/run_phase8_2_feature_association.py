from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mutual_info_score

from ml.evaluation.dataset_loader import iter_split_chunks


OUTPUT = ROOT / "models/phase8_2_feature_association"

CHUNK_SIZE = 10_000
N_BINS = 10
RANDOM_STATE = 42
PERMUTATION_SAMPLE_SIZE = 100_000
N_PERMUTATIONS = 199
PORT_FEATURE = "Destination Port"


def save_json(filename: str, payload: dict) -> None:
    path = OUTPUT / filename
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("Saved:", path)


def safe_entropy(counts) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()

    if total == 0:
        return 0.0

    probabilities = counts[counts > 0] / total
    return float(-np.sum(probabilities * np.log2(probabilities)))


def discretize_numeric(values: np.ndarray, bins: int) -> np.ndarray:
    """Quantile-bin one numeric feature; reserve a code for missing values."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)

    result = np.zeros(len(values), dtype=np.int32)

    if finite.any():
        edges = np.unique(
            np.nanquantile(
                values[finite],
                np.linspace(0.0, 1.0, bins + 1),
            )
        )

        if len(edges) > 1:
            result[finite] = np.digitize(
                values[finite],
                edges[1:-1],
                right=True,
            )

    # Missing values receive a separate category.
    result[~finite] = bins + 1
    return result


def categorical_codes(values: np.ndarray) -> np.ndarray:
    """Encode categorical values, retaining missing values as a category."""
    series = pd.Series(values, dtype="object")
    series = series.where(series.notna(), "__MISSING__")
    codes, _ = pd.factorize(series, sort=True)
    return codes.astype(np.int32)


def class_port_analysis(
    labels: np.ndarray,
    port_values: np.ndarray,
) -> dict:
    result = {}

    for label in sorted(np.unique(labels)):
        mask = labels == label
        ports = port_values[mask]
        valid = ports[np.isfinite(ports)]

        if len(valid):
            counts = Counter(str(int(round(x))) for x in valid)
            ordered = sorted(
                counts.items(),
                key=lambda item: (-item[1], item[0]),
            )

            entropy = safe_entropy(list(counts.values()))
            unique_ports = len(counts)
            dominant_port, dominant_count = ordered[0]

            result[str(label)] = {
                "support": int(mask.sum()),
                "valid_port_records": int(len(valid)),
                "unique_ports": int(unique_ports),
                "dominant_port": dominant_port,
                "dominant_port_count": int(dominant_count),
                "dominant_port_share": float(
                    dominant_count / len(valid)
                ),
                "port_entropy_bits": entropy,
                "normalized_port_entropy": (
                    float(entropy / np.log2(unique_ports))
                    if unique_ports > 1
                    else 0.0
                ),
                "top_10_ports": {
                    port: int(count)
                    for port, count in ordered[:10]
                },
            }
        else:
            result[str(label)] = {
                "support": int(mask.sum()),
                "valid_port_records": 0,
                "unique_ports": 0,
                "dominant_port": None,
                "dominant_port_count": 0,
                "dominant_port_share": None,
                "port_entropy_bits": None,
                "normalized_port_entropy": None,
                "top_10_ports": {},
            }

    return result


def port_label_contingency(
    labels: np.ndarray,
    port_values: np.ndarray,
) -> dict:
    valid = np.isfinite(port_values)

    label_codes, label_names = pd.factorize(
        labels[valid],
        sort=True,
    )
    port_strings = np.asarray(
        [str(int(round(x))) for x in port_values[valid]],
        dtype=object,
    )
    port_codes, port_names = pd.factorize(
        port_strings,
        sort=True,
    )

    table = np.zeros(
        (len(port_names), len(label_names)),
        dtype=np.int64,
    )
    np.add.at(table, (port_codes, label_codes), 1)

    return {
        "records_with_valid_port": int(valid.sum()),
        "unique_ports": int(len(port_names)),
        "classes": [str(x) for x in label_names],
        "port_label_mutual_information_bits": float(
            mutual_info_score(label_codes, port_codes) / np.log(2)
        ),
        "port_entropy_bits": safe_entropy(table.sum(axis=1)),
        "label_entropy_bits": safe_entropy(table.sum(axis=0)),
    }


def permutation_test(
    port_codes: np.ndarray,
    label_codes: np.ndarray,
) -> dict:
    """Test port-label MI against shuffled labels on a fixed sample."""
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(
        PERMUTATION_SAMPLE_SIZE,
        len(label_codes),
    )

    indices = rng.choice(
        len(label_codes),
        size=sample_size,
        replace=False,
    )

    ports = port_codes[indices]
    labels = label_codes[indices]

    observed = mutual_info_score(labels, ports) / np.log(2)

    null_values = np.empty(N_PERMUTATIONS, dtype=np.float64)

    for i in range(N_PERMUTATIONS):
        shuffled = rng.permutation(labels)
        null_values[i] = (
            mutual_info_score(shuffled, ports) / np.log(2)
        )

        if (i + 1) % 25 == 0:
            print(
                f"Permutation {i + 1}/{N_PERMUTATIONS}"
            )

    p_value = (
        1 + int(np.sum(null_values >= observed))
    ) / (N_PERMUTATIONS + 1)

    null_mean = float(null_values.mean())
    null_std = float(null_values.std(ddof=1))

    return {
        "sample_size": int(sample_size),
        "permutations": N_PERMUTATIONS,
        "random_state": RANDOM_STATE,
        "observed_mutual_information_bits": float(observed),
        "null_mean_bits": null_mean,
        "null_std_bits": null_std,
        "observed_minus_null_mean_bits": float(
            observed - null_mean
        ),
        "empirical_p_value": float(p_value),
        "null_95th_percentile_bits": float(
            np.quantile(null_values, 0.95)
        ),
        "null_99th_percentile_bits": float(
            np.quantile(null_values, 0.99)
        ),
        "interpretation": (
            "The permutation test measures association beyond "
            "the shuffled-label null on this sample. It does not "
            "establish causation or eliminate dataset bias."
        ),
    }


def main() -> None:
    started = time.time()

    print("Phase 8.2: Feature Association Analysis")
    print("Evaluation split: validation only")
    print("Training: not performed")
    print("Test split: not accessed")

    feature_chunks: dict[str, list[np.ndarray]] = {}
    label_chunks = []
    total_records = 0

    for chunk_number, chunk in enumerate(
        iter_split_chunks(
            "validation",
            chunk_size=CHUNK_SIZE,
        ),
        start=1,
    ):
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .astype(str)
            .to_numpy()
        )

        features = chunk.drop(columns=["Label"])

        if not feature_chunks:
            feature_chunks = {
                name: []
                for name in features.columns
            }

        if list(features.columns) != list(feature_chunks):
            raise RuntimeError("Feature columns or order changed.")

        for name in feature_chunks:
            values = pd.to_numeric(
                features[name],
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            values[~np.isfinite(values)] = np.nan
            feature_chunks[name].append(values)

        label_chunks.append(labels)
        total_records += len(labels)

        print(
            f"Loaded chunk {chunk_number} | "
            f"records: {total_records:,}"
        )

    if not label_chunks:
        raise RuntimeError("Validation loader returned no records.")

    labels = np.concatenate(label_chunks)
    feature_values = {
        name: np.concatenate(chunks)
        for name, chunks in feature_chunks.items()
    }

    if len(labels) != total_records:
        raise RuntimeError("Unexpected validation record count.")

    if PORT_FEATURE not in feature_values:
        raise RuntimeError("Destination Port feature not found.")

    if len(feature_values) != 77:
        raise RuntimeError(
            f"Expected 77 features, found {len(feature_values)}."
        )

    print("\nValidation data loaded.")
    print("Records:", f"{total_records:,}")
    print("Features:", len(feature_values))
    print("Classes:", len(np.unique(labels)))

    port_values = feature_values[PORT_FEATURE]
    port_valid = np.isfinite(port_values)

    # Ports are semantically categorical, not continuous.
    port_strings = (
        pd.Series(port_values)
        .round()
        .astype("Int64")
        .astype("string")
        .fillna("__MISSING__")
        .to_numpy(dtype=object)
    )
    port_codes = categorical_codes(port_strings)

    label_codes, label_names = pd.factorize(
        labels,
        sort=True,
    )

    label_entropy = safe_entropy(
        np.bincount(label_codes)
    )

    print("\nCalculating feature-label mutual information...")

    feature_results = []

    for index, (name, values) in enumerate(
        feature_values.items(),
        start=1,
    ):
        if name == PORT_FEATURE:
            codes = port_codes
            method = "categorical"
        else:
            codes = discretize_numeric(values, N_BINS)
            method = f"quantile_discretization_{N_BINS}_bins"

        mi_bits = float(
            mutual_info_score(label_codes, codes) / np.log(2)
        )

        feature_results.append({
            "feature": name,
            "method": method,
            "mutual_information_bits": mi_bits,
            "normalized_by_label_entropy": (
                float(mi_bits / label_entropy)
                if label_entropy > 0
                else None
            ),
            "unique_discretized_values": int(
                len(np.unique(codes))
            ),
            "missing_records": int(
                np.sum(~np.isfinite(values))
            ),
        })

        print(
            f"[{index:02d}/77] {name}: "
            f"{mi_bits:.6f} bits"
        )

    feature_results.sort(
        key=lambda item: item["mutual_information_bits"],
        reverse=True,
    )

    for rank, item in enumerate(feature_results, start=1):
        item["rank"] = rank

    port_analysis = class_port_analysis(
        labels,
        port_values,
    )

    contingency = port_label_contingency(
        labels,
        port_values,
    )

    permutation = permutation_test(
        port_codes,
        label_codes,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    save_json(
        "feature_mutual_information.json",
        {
            "records": int(total_records),
            "classes": [str(x) for x in label_names],
            "label_entropy_bits": label_entropy,
            "binning_method": (
                "Equal-frequency quantile discretization "
                "of each numeric feature on validation data."
            ),
            "destination_port_method": (
                "Categorical encoding; not quantile-binned."
            ),
            "features": feature_results,
            "caution": (
                "These are descriptive validation-set associations. "
                "Quantile binning is fitted on validation values for "
                "descriptive analysis, not model training. MI values "
                "can be affected by feature cardinality, binning, "
                "class imbalance, and finite-sample bias."
            ),
        },
    )

    save_json(
        "class_port_entropy.json",
        {
            "records": int(total_records),
            "port_feature": PORT_FEATURE,
            "classes": port_analysis,
            "entropy_unit": "bits",
        },
    )

    save_json(
        "port_class_association.json",
        {
            "port_feature": PORT_FEATURE,
            **contingency,
            "normalized_mutual_information": (
                float(
                    contingency[
                        "port_label_mutual_information_bits"
                    ] / contingency["label_entropy_bits"]
                )
                if contingency["label_entropy_bits"] > 0
                else None
            ),
        },
    )

    save_json(
        "permutation_test.json",
        permutation,
    )

    elapsed = time.time() - started

    metadata = {
        "experiment": "Phase 8.2 Feature Association",
        "evaluation_split": "validation",
        "training_performed": False,
        "test_split_accessed": False,
        "records": int(total_records),
        "feature_count": len(feature_values),
        "class_count": int(len(label_names)),
        "random_state": RANDOM_STATE,
        "numeric_feature_bins": N_BINS,
        "permutation_sample_size": permutation["sample_size"],
        "permutations": N_PERMUTATIONS,
        "chunk_size": CHUNK_SIZE,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": float(elapsed),
    }

    save_json("run_metadata.json", metadata)

    lines = [
        "# Phase 8.2 — Feature Association Analysis",
        "",
        "## Experimental scope",
        "",
        f"- Validation records: {total_records:,}",
        f"- Features: {len(feature_values)}",
        f"- Classes: {len(label_names)}",
        "- Training performed: No",
        "- Test split accessed: No",
        "",
        "## Top 15 features by mutual information",
        "",
        "| Rank | Feature | MI (bits) | Normalized MI |",
        "|---:|---|---:|---:|",
    ]

    for item in feature_results[:15]:
        normalized = item["normalized_by_label_entropy"]
        normalized_text = (
            f"{normalized:.6f}"
            if normalized is not None
            else "N/A"
        )
        lines.append(
            f"| {item['rank']} | {item['feature']} | "
            f"{item['mutual_information_bits']:.6f} | "
            f"{normalized_text} |"
        )

    port_rank = next(
        item["rank"]
        for item in feature_results
        if item["feature"] == PORT_FEATURE
    )

    lines.extend([
        "",
        "## Destination Port findings",
        "",
        f"- Mutual-information rank: {port_rank}/77",
        (
            "- Port-label mutual information: "
            f"{contingency['port_label_mutual_information_bits']:.6f} bits"
        ),
        (
            "- Permutation-test observed MI: "
            f"{permutation['observed_mutual_information_bits']:.6f} bits"
        ),
        (
            "- Permutation empirical p-value: "
            f"{permutation['empirical_p_value']:.6f}"
        ),
        "",
        "## Interpretation limitations",
        "",
        "- Association does not establish causation.",
        "- Quantile discretization affects numeric-feature MI estimates.",
        "- High-cardinality features can have upward-biased MI estimates.",
        "- Rare classes have limited statistical support.",
        "- Permutation results apply to the specified sample and null procedure.",
        "- Validation-set analysis does not establish generalization to other networks.",
        "",
    ])

    report_path = OUTPUT / "phase8_2_analysis.md"
    report_path.write_text("\n".join(lines))
    print("Saved:", report_path)

    print("\nTop 15 features:")
    for item in feature_results[:15]:
        print(
            f"{item['rank']:2d}. {item['feature']:<35} "
            f"{item['mutual_information_bits']:.6f} bits"
        )

    print("\nDestination Port rank:", f"{port_rank}/77")
    print(
        "Permutation p-value:",
        f"{permutation['empirical_p_value']:.6f}",
    )
    print("Elapsed seconds:", f"{elapsed:.2f}")


if __name__ == "__main__":
    main()
