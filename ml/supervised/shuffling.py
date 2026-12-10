"""Deterministic bounded-memory shuffling for streaming training data."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import pandas as pd


def iter_shuffled_batches(
    chunks: Iterable[pd.DataFrame],
    *,
    batch_size: int,
    buffer_size: int,
    random_state: int,
) -> Iterator[pd.DataFrame]:
    """Shuffle records across chunks without loading the full dataset."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if buffer_size < batch_size:
        raise ValueError("buffer_size must be at least batch_size.")

    rng = np.random.default_rng(random_state)
    buffer: list[pd.DataFrame] = []
    buffered_records = 0

    def emit_batch() -> pd.DataFrame:
        nonlocal buffered_records

        combined = pd.concat(buffer, ignore_index=True)
        positions = rng.choice(
            len(combined),
            size=batch_size,
            replace=False,
        )

        selected = combined.iloc[positions].reset_index(drop=True)
        remaining = combined.drop(
            combined.index[positions]
        ).reset_index(drop=True)

        buffer.clear()
        if not remaining.empty:
            buffer.append(remaining)

        buffered_records = len(remaining)
        return selected

    for chunk in chunks:
        if chunk.empty:
            continue

        buffer.append(chunk.reset_index(drop=True))
        buffered_records += len(chunk)

        while buffered_records >= buffer_size:
            yield emit_batch()

    if buffered_records:
        combined = pd.concat(buffer, ignore_index=True)
        order = rng.permutation(len(combined))

        for start in range(0, len(order), batch_size):
            positions = order[start : start + batch_size]
            yield combined.iloc[positions].reset_index(drop=True)

    buffer.clear()
