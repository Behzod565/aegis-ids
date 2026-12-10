from functools import lru_cache
from pathlib import Path
import math

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/inference", tags=["inference"])

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models/phase3_hist_gradient/model.joblib"


@lru_cache(maxsize=1)
def load_frozen_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Frozen model not found: {MODEL_PATH}")

    bundle = joblib.load(MODEL_PATH)

    required = {"model", "preprocessor", "classes"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise RuntimeError("Unexpected model bundle structure.")

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    feature_names = list(preprocessor.feature_names)

    if not feature_names:
        raise RuntimeError("The model has no feature definitions.")

    if len(feature_names) != len(set(feature_names)):
        raise RuntimeError("Duplicate model feature names detected.")

    return {
        "model": model,
        "preprocessor": preprocessor,
        "classes": [str(x) for x in bundle["classes"]],
        "feature_names": feature_names,
    }


class PredictionRequest(BaseModel):
    features: dict[str, float | None]


@router.get("/model-info")
def model_info():
    try:
        bundle = load_frozen_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return {
        "status": "ready",
        "model": "phase3_hist_gradient",
        "model_type": type(bundle["model"]).__name__,
        "feature_count": len(bundle["feature_names"]),
        "class_count": len(bundle["classes"]),
        "feature_names": bundle["feature_names"],
        "classes": bundle["classes"],
        "training_status": "frozen",
        "test_evaluation_status": "completed_once",
    }


@router.post("/predict")
def predict(request: PredictionRequest):
    try:
        bundle = load_frozen_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    feature_names = bundle["feature_names"]
    supplied = request.features

    missing = [name for name in feature_names if name not in supplied]
    unexpected = [name for name in supplied if name not in feature_names]

    if missing or unexpected:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features do not match the frozen model.",
                "missing_features": missing,
                "unexpected_features": unexpected,
                "expected_feature_count": len(feature_names),
            },
        )

    for name, value in supplied.items():
        if value is None or isinstance(value, bool):
            raise HTTPException(
                status_code=422,
                detail=f"Feature '{name}' must be a finite number.",
            )

        if not math.isfinite(value):
            raise HTTPException(
                status_code=422,
                detail=f"Feature '{name}' must be a finite number.",
            )

    try:
        ordered = {name: supplied[name] for name in feature_names}
        frame = pd.DataFrame([ordered], columns=feature_names)

        transformed = bundle["preprocessor"].transform(frame)

        model = bundle["model"]
        predicted = str(model.predict(transformed)[0])
        probabilities = model.predict_proba(transformed)[0]

        model_classes = [str(x) for x in model.classes_]

        if len(model_classes) != len(probabilities):
            raise RuntimeError("Model probability output is inconsistent.")

        ranked = sorted(
            zip(model_classes, probabilities),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        confidence = float(max(probabilities))

        return {
            "prediction": predicted,
            "confidence": confidence,
            "confidence_percent": round(confidence * 100, 4),
            "top_predictions": [
                {
                    "class": label,
                    "probability": float(probability),
                    "probability_percent": round(float(probability) * 100, 4),
                }
                for label, probability in ranked[:5]
            ],
            "model": "phase3_hist_gradient",
            "model_status": "frozen",
            "input_feature_count": len(feature_names),
            "disclaimer": (
                "Research-model prediction. Confidence is not a calibrated "
                "probability of real-world threat or malicious intent."
            ),
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        )
