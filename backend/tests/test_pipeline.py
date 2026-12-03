
import numpy as np
import pandas as pd

from ml.preprocessing.pipeline import build_preprocessing_pipeline


def test_numeric_and_categorical_features():
    X = pd.DataFrame({
        "Duration": [100, 200, 300, 400],
        "Packets": [10, 20, 30, 40],
        "Protocol": ["TCP", "UDP", "TCP", "ICMP"],
    })

    pipeline = build_preprocessing_pipeline(X)
    transformed = pipeline.fit_transform(X)

    assert transformed.shape[0] == 4
    assert transformed.shape[1] == 5
    assert np.isfinite(transformed).all()


def test_missing_numeric_values():
    X = pd.DataFrame({
        "Duration": [100.0, np.nan, 300.0],
        "Packets": [10.0, 20.0, 30.0],
    })

    pipeline = build_preprocessing_pipeline(X)
    transformed = pipeline.fit_transform(X)

    assert np.isfinite(transformed).all()


def test_missing_categorical_values():
    X = pd.DataFrame({
        "Protocol": ["TCP", None, "UDP"],
    })

    pipeline = build_preprocessing_pipeline(X)
    transformed = pipeline.fit_transform(X)

    assert transformed.shape[0] == 3
    assert np.isfinite(transformed).all()


def test_unknown_category_is_supported():
    X_train = pd.DataFrame({
        "Protocol": ["TCP", "UDP", "TCP"],
    })

    X_test = pd.DataFrame({
        "Protocol": ["ICMP"],
    })

    pipeline = build_preprocessing_pipeline(X_train)
    pipeline.fit(X_train)

    transformed = pipeline.transform(X_test)

    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()
