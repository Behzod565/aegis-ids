import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.prepare import (
    DatasetPreparationError,
    separate_features_and_labels,
    impute_missing_values,
)
from ml.preprocessing.pipeline import build_preprocessing_pipeline

def test_separate_features_and_labels():
    df = pd.DataFrame({
        "Duration": [100, 200, 300],
        "Packets": [10, 20, 30],
        "Label": ["BENIGN", "ATTACK", "BENIGN"],
    })

    X, y, dropped = separate_features_and_labels(df)

    assert list(X.columns) == ["Duration", "Packets"]
    assert list(y) == ["BENIGN", "ATTACK", "BENIGN"]
    assert dropped == []


def test_preserve_categorical_columns():
    df = pd.DataFrame({
        "Duration": [100, 200],
        "Protocol": ["TCP", "UDP"],
        "Label": ["BENIGN", "ATTACK"],
    })

    X, y, dropped = separate_features_and_labels(df)

    assert list(X.columns) == ["Duration", "Protocol"]
    assert list(X["Protocol"]) == ["TCP", "UDP"]
    assert list(y) == ["BENIGN", "ATTACK"]
    assert dropped == []

def test_reject_missing_label_column():
    df = pd.DataFrame({"Duration": [100, 200]})

    with pytest.raises(DatasetPreparationError):
        separate_features_and_labels(df)


def test_remove_rows_with_missing_labels():
    df = pd.DataFrame({
        "Duration": [100, 200, 300],
        "Label": ["BENIGN", None, "ATTACK"],
    })

    X, y, dropped = separate_features_and_labels(df)

    assert len(X) == 2
    assert list(y) == ["BENIGN", "ATTACK"]


def test_impute_missing_values():
    X_train = pd.DataFrame({
        "Duration": [10.0, None, 30.0],
        "Packets": [2.0, 4.0, 6.0],
    })

    X_test = pd.DataFrame({
        "Duration": [None, 50.0],
        "Packets": [8.0, 10.0],
    })

    train, test, dropped = impute_missing_values(
        X_train, X_test
    )

    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0
    assert train.loc[1, "Duration"] == 20.0
    assert test.loc[0, "Duration"] == 20.0
    assert dropped == []

def test_drop_completely_empty_columns():
    df = pd.DataFrame({
        "Duration": [100, 200],
        "Empty": [None, None],
        "Label": ["BENIGN", "ATTACK"],
    })

    X, y, dropped = separate_features_and_labels(df)

    assert list(X.columns) == ["Duration"]
    assert dropped == ["Empty"]

def test_replace_infinite_numeric_values():
    df = pd.DataFrame({
        "Rate": [10.0, np.inf, -np.inf],
        "Label": ["BENIGN", "ATTACK", "BENIGN"],
    })

    X, y, dropped = separate_features_and_labels(df)

    assert X["Rate"].iloc[0] == 10.0
    assert X["Rate"].iloc[1:].isna().all()
    assert dropped == []

def test_pipeline_handles_infinite_values():
    X = pd.DataFrame({
        "Duration": [100.0, np.inf, -np.inf, 400.0],
        "Packets": [10.0, 20.0, 30.0, 40.0],
    })

    from ml.preprocessing.prepare import separate_features_and_labels

    df = X.copy()
    df["Label"] = ["BENIGN", "ATTACK", "BENIGN", "ATTACK"]

    X_clean, _, _ = separate_features_and_labels(df)

    pipeline = build_preprocessing_pipeline(X_clean)
    transformed = pipeline.fit_transform(X_clean)

    assert np.isfinite(transformed).all()
