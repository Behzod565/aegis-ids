"""Memory-conscious CIC-IDS2017 loader using existing grouped assignments."""

import sqlite3
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ml.evaluation.grouped_split import (
    DATA_DIR,
    DATABASE,
    feature_hash,
)

VALID_SPLITS = {"train", "validation", "test"}
DEFAULT_CHUNK_SIZE = 50_000


class DatasetIntegrityError(RuntimeError):
    """Raised when processed records do not match the grouped index."""


def _normalize_features(features: pd.DataFrame) -> pd.DataFrame:
    """Apply the same infinity normalization used during index creation."""
    numeric = features.select_dtypes(include="number").columns

    if len(numeric):
        features = features.copy()
        features[numeric] = features[numeric].replace(
            [np.inf, -np.inf], np.nan
        )

    return features


def _lookup_chunk(
    connection: sqlite3.Connection,
    features: pd.DataFrame,
    labels: pd.Series,
) -> list[tuple[str, int, str | None]]:
    """Resolve each row's hash to its existing group assignment."""

    connection.execute("""
        CREATE TEMP TABLE IF NOT EXISTS batch_hashes (
            row_index INTEGER PRIMARY KEY,
            group_hash TEXT NOT NULL
        )
    """)

    connection.execute("DELETE FROM batch_hashes")

    hashes = [
        (index, feature_hash(row))
        for index, row in enumerate(
            features.itertuples(index=False, name=None)
        )
    ]

    connection.executemany(
        "INSERT INTO batch_hashes (row_index, group_hash) VALUES (?, ?)",
        hashes,
    )

    results = connection.execute("""
        SELECT
            batch_hashes.row_index,
            groups.label,
            groups.conflict,
            groups.split
        FROM batch_hashes
        LEFT JOIN groups
            ON groups.group_hash = batch_hashes.group_hash
        ORDER BY batch_hashes.row_index
    """).fetchall()

    if len(results) != len(labels):
        raise DatasetIntegrityError(
            "SQLite lookup returned an unexpected number of rows."
        )

    resolved = []

    for row_index, indexed_label, conflict, split in results:
        actual_label = str(labels.iloc[row_index])

        if indexed_label is None:
            raise DatasetIntegrityError(
                f"Record {row_index} in the current chunk "
                "has no matching feature group."
            )

        if not conflict and indexed_label != actual_label:
            raise DatasetIntegrityError(
                f"Label mismatch at chunk row {row_index}: "
                f"CSV={actual_label!r}, index={indexed_label!r}."
            )

        resolved.append((indexed_label, conflict, split))

    return resolved


def iter_split_chunks(
    split: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    data_dir: Path = DATA_DIR,
    database: Path = DATABASE,
) -> Iterator[pd.DataFrame]:
    """
    Yield non-conflicting records belonging to one existing split.

    Returned DataFrames retain the original 77 feature columns and Label.
    No split is regenerated, and the complete dataset is never loaded.
    """

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split {split!r}. Choose one of {sorted(VALID_SPLITS)}."
        )

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    data_dir = Path(data_dir)
    database = Path(database)

    files = sorted(data_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No processed CSV files found in {data_dir}")

    if not database.is_file():
        raise FileNotFoundError(f"Group index not found: {database}")

    connection = sqlite3.connect(database)

    try:
        for path in files:
            for chunk in pd.read_csv(path, chunksize=chunk_size):
                if "Label" not in chunk.columns:
                    raise DatasetIntegrityError(
                        f"Missing Label column in {path.name}."
                    )

                labels = chunk["Label"].astype("string").str.strip()
                features = _normalize_features(
                    chunk.drop(columns=["Label"])
                )

                resolved = _lookup_chunk(
                    connection,
                    features,
                    labels,
                )

                selected_indices = [
                    index
                    for index, (_, conflict, assigned_split)
                    in enumerate(resolved)
                    if not conflict and assigned_split == split
                ]

                if selected_indices:
                    yield chunk.iloc[selected_indices].reset_index(drop=True)

    finally:
        connection.close()


def audit_dataset(
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    data_dir: Path = DATA_DIR,
    database: Path = DATABASE,
) -> dict:
    """
    Scan every processed record and summarize its existing assignment.

    Conflicting groups are counted separately and excluded from split totals.
    """

    totals = Counter()
    class_counts = {
        split: Counter()
        for split in VALID_SPLITS
    }

    data_dir = Path(data_dir)
    database = Path(database)

    files = sorted(data_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No processed CSV files found in {data_dir}")

    connection = sqlite3.connect(database)

    try:
        for path in files:
            print(f"Auditing {path.name}...")

            for chunk in pd.read_csv(path, chunksize=chunk_size):
                labels = chunk["Label"].astype("string").str.strip()
                features = _normalize_features(
                    chunk.drop(columns=["Label"])
                )

                resolved = _lookup_chunk(
                    connection,
                    features,
                    labels,
                )

                for actual_label, (indexed_label, conflict, split) in zip(
                    labels, resolved
                ):
                    totals["records"] += 1

                    if conflict:
                        totals["conflicting_records"] += 1
                        continue

                    if split not in VALID_SPLITS:
                        raise DatasetIntegrityError(
                            f"Non-conflicting group has invalid split: {split!r}"
                        )

                    totals[f"{split}_records"] += 1
                    class_counts[split][str(actual_label)] += 1

        return {
            "records": totals["records"],
            "conflicting_records": totals["conflicting_records"],
            "assigned_records": sum(
                totals[f"{split}_records"]
                for split in VALID_SPLITS
            ),
            "splits": {
                split: {
                    "records": totals[f"{split}_records"],
                    "classes": dict(sorted(class_counts[split].items())),
                }
                for split in ("train", "validation", "test")
            },
        }

    finally:
        connection.close()
