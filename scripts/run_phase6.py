import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.evaluation.dataset_loader import iter_split_chunks

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"
METRICS_PATH = ROOT / "models/phase3_hist_gradient/validation_metrics.json"
OUTPUT = ROOT / "models/phase6_permutation_importance"
REPORTS = ROOT / "reports"

CAP = 1000
MIN_SUPPORT = 30
REPEATS = 5
SEED = 42
CHUNK_SIZE = 50_000


def main():
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    full_metrics = json.loads(METRICS_PATH.read_text())

    model = bundle["model"]
    processor = bundle["preprocessor"]
    classes = list(bundle["classes"])
    feature_names = list(processor.feature_names)

    supports = {
        c: int(full_metrics["classification_report"][c]["support"])
        for c in classes
    }

    evaluated = [c for c in classes if supports[c] >= MIN_SUPPORT]
    excluded = [c for c in classes if supports[c] < MIN_SUPPORT]

    print("Primary evaluation classes:", len(evaluated))
    print("Excluded low-support classes:", excluded)

    reservoirs = {
        c: np.empty((min(CAP, supports[c]), len(feature_names)),
                    dtype=np.float64)
        for c in evaluated
    }
    seen = {c: 0 for c in evaluated}
    rngs = {
        c: np.random.default_rng(SEED + i)
        for i, c in enumerate(evaluated)
    }

    print("\nCollecting deterministic validation samples...")

    for chunk in iter_split_chunks("validation", chunk_size=CHUNK_SIZE):
        labels = (
            chunk["Label"].astype("string").str.strip().astype(str).to_numpy()
        )
        raw = chunk.drop(columns=["Label"]).to_numpy(
            dtype=np.float64, copy=True
        )
        raw[~np.isfinite(raw)] = np.nan

        for c in evaluated:
            rows = raw[labels == c]
            reservoir = reservoirs[c]
            rng = rngs[c]

            for row in rows:
                seen[c] += 1
                n = seen[c]

                if n <= CAP:
                    reservoir[n - 1] = row
                else:
                    j = rng.integers(0, n)
                    if j < CAP:
                        reservoir[j] = row

    sample_X = np.concatenate(
        [reservoirs[c][:min(seen[c], CAP)] for c in evaluated]
    )
    sample_y = np.concatenate([
        np.full(min(seen[c], CAP), c, dtype=object)
        for c in evaluated
    ])

    shuffle_rng = np.random.default_rng(SEED)
    order = shuffle_rng.permutation(len(sample_y))
    sample_X = sample_X[order]
    sample_y = sample_y[order]

    print("Sample records:", len(sample_y))
    print("Sample class distribution:")
    for c in evaluated:
        print(f"  {c}: {min(seen[c], CAP):,}")

    X = processor.transform(
        pd.DataFrame(sample_X, columns=feature_names)
    )

    def macro_f1_scorer(estimator, features, labels):
        predictions = estimator.predict(features)
        predictions = np.asarray([
            p if p in evaluated else "__OTHER__"
            for p in predictions
        ])
        return f1_score(
            labels,
            predictions,
            labels=evaluated,
            average="macro",
            zero_division=0,
        )

    baseline = macro_f1_scorer(model, X, sample_y)
    print(f"\nSample baseline macro F1: {baseline:.6f}")

    print("\nCalculating permutation importance...")
    result = permutation_importance(
        model,
        X,
        sample_y,
        scoring=macro_f1_scorer,
        n_repeats=REPEATS,
        random_state=SEED,
        n_jobs=1,
    )

    ranking = sorted(
        [
            {
                "feature": feature_names[i],
                "importance_mean": float(result.importances_mean[i]),
                "importance_std": float(result.importances_std[i]),
                "repetitions": result.importances[i].tolist(),
            }
            for i in range(len(feature_names))
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    payload = {
        "experiment": "Phase 6 permutation feature importance",
        "model": "HistGradientBoostingClassifier",
        "metric": "Macro F1",
        "sampling": "Deterministic per-class reservoir sampling",
        "sample_cap_per_class": CAP,
        "minimum_validation_support": MIN_SUPPORT,
        "sample_records": len(sample_y),
        "sample_class_distribution": {
            c: min(seen[c], CAP) for c in evaluated
        },
        "evaluated_classes": evaluated,
        "excluded_low_support_classes": {
            c: supports[c] for c in excluded
        },
        "baseline_sample_macro_f1": float(baseline),
        "repetitions": REPEATS,
        "random_seed": SEED,
        "feature_count": len(feature_names),
        "ranking": ranking,
        "validation_split_only": True,
        "test_split_accessed": False,
        "elapsed_seconds": round(time.time() - started, 2),
    }

    (OUTPUT / "importance.json").write_text(
        json.dumps(payload, indent=2)
    )

    pd.DataFrame([
        {
            "rank": i,
            "feature": item["feature"],
            "importance_mean": item["importance_mean"],
            "importance_std": item["importance_std"],
        }
        for i, item in enumerate(ranking, 1)
    ]).to_csv(OUTPUT / "importance.csv", index=False)

    lines = [
        "# AEGIS-IDS Phase 6 — Permutation Feature Importance",
        "",
        "**Model:** HistGradientBoostingClassifier",
        "**Evaluation:** Validation split only",
        "**Metric:** Macro F1",
        "**Test split accessed:** No",
        "",
        "## Experimental design",
        "",
        f"- Sample cap: {CAP} records per class.",
        f"- Minimum validation support: {MIN_SUPPORT}.",
        f"- Evaluated classes: {len(evaluated)}.",
        f"- Excluded low-support classes: {', '.join(excluded)}.",
        f"- Permutation repetitions: {REPEATS}.",
        f"- Random seed: {SEED}.",
        f"- Sample size: {len(sample_y):,}.",
        f"- Sample baseline macro F1: {baseline:.6f}.",
        "",
        "## Feature ranking",
        "",
        "| Rank | Feature | Mean F1 decrease | Std. deviation |",
        "|---:|---|---:|---:|",
    ]

    for i, item in enumerate(ranking, 1):
        lines.append(
            f"| {i} | {item['feature']} | "
            f"{item['importance_mean']:.6f} | "
            f"{item['importance_std']:.6f} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Importance measures predictive reliance, not causation.",
        "- Correlated features can distribute or mask importance.",
        "- Low-support classes were excluded from the primary metric.",
        "- Results describe this sampled validation distribution.",
        "- Negative importance means permutation improved the score.",
        "- No test records were accessed.",
        "",
    ])

    (REPORTS / "phase6_permutation_importance.md").write_text(
        "\n".join(lines)
    )

    print("\nTop 15 features:")
    for i, item in enumerate(ranking[:15], 1):
        print(
            f"{i:2}. {item['feature']:<35} "
            f"{item['importance_mean']:+.6f} "
            f"(SD {item['importance_std']:.6f})"
        )

    print("\nSaved:")
    print(OUTPUT / "importance.json")
    print(OUTPUT / "importance.csv")
    print(REPORTS / "phase6_permutation_importance.md")
    print("Test split accessed: NO")
    print(f"Elapsed: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
