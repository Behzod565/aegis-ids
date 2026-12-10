# AEGIS-IDS — Phase 10: Frozen Model Integration

## Objective

Integrate the previously evaluated Phase 3 HistGradientBoosting model
into the FastAPI backend and React frontend without retraining or
modifying the frozen artifact.

## Implemented

- Frozen model loaded from `models/phase3_hist_gradient/model.joblib`.
- Cached model loading to avoid reloading the artifact on every request.
- Model metadata endpoint: `GET /inference/model-info`.
- Single-record prediction endpoint: `POST /inference/predict`.
- Strict feature-name and feature-count validation.
- Original preprocessing object reused for inference.
- Class prediction and top-five class scores returned.
- React interface for submitting feature JSON and viewing predictions.
- Automated inference API tests.
- API documentation available through FastAPI `/docs`.

## Model integrity

Phase 10 does not retrain, tune, or replace the Phase 3 model.
The Phase 9 held-out test results remain unchanged.

Previously recorded Phase 9 test results:

- Test records: 423,558
- Accuracy: 0.993755
- Macro F1: 0.854051
- Weighted F1: 0.993992

These metrics describe the held-out CIC-IDS2017 test partition.
They do not establish performance on external networks or future traffic.

## Important limitations

- This is single-record model inference, not live network monitoring.
- Input features must already be extracted and supplied in the model's
  expected feature schema.
- Model confidence is not a calibrated probability of malicious intent.
- CIC-IDS2017 distribution and feature associations may not represent
  real operational network traffic.
- Rare classes and Web Attack classes have weaker test performance.
- No claim of production-grade detection or external generalization
  is made.

## Verification

The implementation is accepted only if the backend tests and frontend
production build complete successfully.
