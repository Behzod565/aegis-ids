import sqlite3

import pandas as pd
import pytest

from ml.evaluation.dataset_loader import (
    DatasetIntegrityError,
    iter_split_chunks,
)


@pytest.fixture
def tiny_dataset(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    database = tmp_path / "groups.sqlite3"

    rows = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0, 4.0],
        "feature_b": [10.0, 20.0, 30.0, 40.0],
        "Label": ["BENIGN", "DoS", "BENIGN", "DoS"],
    })

    rows.to_csv(data_dir / "sample.csv", index=False)

    from ml.evaluation.grouped_split import feature_hash

    connection = sqlite3.connect(database)
    connection.execute("""
        CREATE TABLE groups (
            group_hash TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1,
            conflict INTEGER NOT NULL DEFAULT 0,
            split TEXT
        )
    """)

    assignments = [
        (feature_hash((1.0, 10.0)), "BENIGN", 0, "train"),
        (feature_hash((2.0, 20.0)), "DoS", 0, "validation"),
        (feature_hash((3.0, 30.0)), "BENIGN", 1, None),
        (feature_hash((4.0, 40.0)), "DoS", 0, "test"),
    ]

    connection.executemany("""
        INSERT INTO groups (group_hash, label, conflict, split)
        VALUES (?, ?, ?, ?)
    """, assignments)

    connection.commit()
    connection.close()

    return data_dir, database


def test_loader_returns_only_requested_split(tiny_dataset):
    data_dir, database = tiny_dataset

    result = pd.concat(
        iter_split_chunks(
            "train",
            chunk_size=2,
            data_dir=data_dir,
            database=database,
        ),
        ignore_index=True,
    )

    assert result["Label"].tolist() == ["BENIGN"]


def test_loader_excludes_conflicting_groups(tiny_dataset):
    data_dir, database = tiny_dataset

    result = list(
        iter_split_chunks(
            "validation",
            chunk_size=4,
            data_dir=data_dir,
            database=database,
        )
    )

    assert len(result) == 1
    assert result[0]["feature_a"].tolist() == [2.0]
    assert 3.0 not in result[0]["feature_a"].tolist()


def test_loader_returns_test_assignment(tiny_dataset):
    data_dir, database = tiny_dataset

    result = pd.concat(
        iter_split_chunks(
            "test",
            chunk_size=4,
            data_dir=data_dir,
            database=database,
        ),
        ignore_index=True,
    )

    assert result["Label"].tolist() == ["DoS"]
    assert result["feature_a"].tolist() == [4.0]


def test_loader_rejects_missing_hash(tiny_dataset):
    data_dir, database = tiny_dataset

    rows = pd.read_csv(data_dir / "sample.csv")
    rows.loc[0, "feature_a"] = 999.0
    rows.to_csv(data_dir / "sample.csv", index=False)

    with pytest.raises(DatasetIntegrityError, match="no matching feature group"):
        list(
            iter_split_chunks(
                "train",
                chunk_size=4,
                data_dir=data_dir,
                database=database,
            )
        )


def test_loader_rejects_wrong_label(tiny_dataset):
    data_dir, database = tiny_dataset

    rows = pd.read_csv(data_dir / "sample.csv")
    rows.loc[0, "Label"] = "DoS"
    rows.to_csv(data_dir / "sample.csv", index=False)

    with pytest.raises(DatasetIntegrityError, match="Label mismatch"):
        list(
            iter_split_chunks(
                "train",
                chunk_size=4,
                data_dir=data_dir,
                database=database,
            )
        )


def test_loader_rejects_invalid_split(tiny_dataset):
    data_dir, database = tiny_dataset

    with pytest.raises(ValueError, match="Invalid split"):
        list(
            iter_split_chunks(
                "unknown",
                data_dir=data_dir,
                database=database,
            )
        )
