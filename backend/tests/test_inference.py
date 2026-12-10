from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_model_info_reports_frozen_model():
    response = client.get("/inference/model-info")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "ready"
    assert data["training_status"] == "frozen"
    assert data["feature_count"] == 77
    assert data["class_count"] == 15
    assert len(data["feature_names"]) == 77


def test_prediction_rejects_missing_features():
    response = client.post(
        "/inference/predict",
        json={"features": {"Destination Port": 443}},
    )

    assert response.status_code == 422
    assert "missing_features" in response.json()["detail"]


def test_prediction_accepts_complete_feature_vector():
    info = client.get("/inference/model-info").json()

    features = {name: 0.0 for name in info["feature_names"]}

    response = client.post(
        "/inference/predict",
        json={"features": features},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_status"] == "frozen"
    assert result["input_feature_count"] == 77
    assert isinstance(result["prediction"], str)
    assert 0 <= result["confidence"] <= 1
    assert len(result["top_predictions"]) == 5
    assert "disclaimer" in result
