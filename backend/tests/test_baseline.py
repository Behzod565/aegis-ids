import numpy as np
import pandas as pd
import pytest

from ml.supervised.baseline import (
    BaselineConfig,
    StreamingPreprocessor,
)


def test_training_fit_and_transform():
    X = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0],
        "feature_b": [10.0, 20.0, 30.0],
    })

    processor = StreamingPreprocessor()
    processor.partial_fit(X.iloc[:2])
    processor.partial_fit(X.iloc[2:])
    processor.finalize()

    transformed = processor.transform(X)

    assert transformed.shape == (3, 2)
    assert np.isfinite(transformed).all()
    assert np.allclose(transformed.mean(axis=0), 0.0)


def test_missing_and_infinite_values():
    X = pd.DataFrame({
        "feature_a": [1.0, np.nan, 3.0],
        "feature_b": [10.0, np.inf, 30.0],
    })

    processor = StreamingPreprocessor()
    processor.partial_fit(X)
    processor.finalize()

    transformed = processor.transform(X)

    assert np.isfinite(transformed).all()


def test_all_missing_training_feature_rejected():
    X = pd.DataFrame({
        "feature_a": [1.0, 2.0],
        "feature_b": [np.nan, np.nan],
    })

    processor = StreamingPreprocessor()
    processor.partial_fit(X)

    with pytest.raises(ValueError, match="entirely missing"):
        processor.finalize()


def test_feature_order_must_match():
    X = pd.DataFrame({
        "feature_a": [1.0, 2.0],
        "feature_b": [10.0, 20.0],
    })

    processor = StreamingPreprocessor()
    processor.partial_fit(X)
    processor.finalize()

    reordered = X[["feature_b", "feature_a"]]

    with pytest.raises(ValueError, match="columns or order changed"):
        processor.transform(reordered)


def test_transform_requires_fitted_processor():
    processor = StreamingPreprocessor()

    with pytest.raises(RuntimeError, match="not been finalized"):
        processor.transform(pd.DataFrame({"feature_a": [1.0]}))


def test_baseline_config_is_reproducible():
    config = BaselineConfig()

    assert config.random_state == 42
    assert config.chunk_size == 10_000
    assert config.to_dict()["alpha"] == 0.0001


def test_train_classifier_incrementally(monkeypatch):
    import ml.supervised.train_baseline as trainer

    train_chunks = [
        pd.DataFrame({
            "feature_a": [0.0, 0.1],
            "feature_b": [1.0, 1.1],
            "Label": ["BENIGN", "BENIGN"],
        }),
        pd.DataFrame({
            "feature_a": [1.0, 1.1],
            "feature_b": [0.0, 0.1],
            "Label": ["Bot", "Bot"],
        }),
    ]

    requested_splits = []

    def fake_iter_split_chunks(split, chunk_size):
        requested_splits.append(split)
        yield from train_chunks

    monkeypatch.setattr(
        trainer,
        "iter_split_chunks",
        fake_iter_split_chunks,
    )

    processor = StreamingPreprocessor()
    for chunk in train_chunks:
        processor.partial_fit(chunk.drop(columns=["Label"]))
    processor.finalize()

    config = BaselineConfig(chunk_size=2)
    classes = ["BENIGN", "Bot"]

    classifier, records = trainer.train_classifier(
        processor,
        classes,
        config,
    )

    assert records == 4
    assert classifier.classes_.tolist() == classes
    assert requested_splits == ["train"]


def test_validation_metrics_and_split_isolation(monkeypatch):
    import ml.supervised.train_baseline as trainer

    validation_chunks = [
        pd.DataFrame({
            "feature_a": [0.0, 0.1, 1.0, 1.1],
            "feature_b": [1.0, 1.1, 0.0, 0.1],
            "Label": ["BENIGN", "BENIGN", "Bot", "Bot"],
        }),
    ]

    requested_splits = []

    def fake_iter_split_chunks(split, chunk_size):
        requested_splits.append(split)
        if split == "validation":
            yield from validation_chunks
        else:
            raise AssertionError(f"Unexpected split requested: {split}")

    monkeypatch.setattr(
        trainer,
        "iter_split_chunks",
        fake_iter_split_chunks,
    )

    train_features = validation_chunks[0].drop(columns=["Label"])

    processor = StreamingPreprocessor()
    processor.partial_fit(train_features)
    processor.finalize()

    from sklearn.linear_model import SGDClassifier

    classifier = SGDClassifier(
        loss="log_loss",
        random_state=42,
    )

    X = processor.transform(train_features)
    y = validation_chunks[0]["Label"].to_numpy()

    classifier.partial_fit(
        X,
        y,
        classes=np.array(["BENIGN", "Bot"]),
    )

    metrics, records = trainer.evaluate_classifier(
        classifier,
        processor,
        ["BENIGN", "Bot"],
        BaselineConfig(chunk_size=10),
    )

    assert records == 4
    assert metrics["validation_records"] == 4
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert requested_splits == ["validation"]
