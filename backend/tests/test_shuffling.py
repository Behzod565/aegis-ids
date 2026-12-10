import pandas as pd
import pytest

from ml.supervised.shuffling import iter_shuffled_batches


def make_chunks():
    return [
        pd.DataFrame({
            "record_id": list(range(0, 10)),
            "Label": ["A"] * 10,
        }),
        pd.DataFrame({
            "record_id": list(range(10, 20)),
            "Label": ["B"] * 10,
        }),
        pd.DataFrame({
            "record_id": list(range(20, 30)),
            "Label": ["C"] * 10,
        }),
    ]


def collect(seed):
    batches = list(
        iter_shuffled_batches(
            make_chunks(),
            batch_size=5,
            buffer_size=10,
            random_state=seed,
        )
    )
    return batches


def test_shuffle_preserves_every_record_exactly_once():
    batches = collect(42)

    records = [
        record
        for batch in batches
        for record in batch["record_id"].tolist()
    ]

    assert sorted(records) == list(range(30))
    assert len(records) == len(set(records))


def test_shuffle_is_deterministic():
    first = collect(42)
    second = collect(42)

    first_order = [
        value
        for batch in first
        for value in batch["record_id"].tolist()
    ]
    second_order = [
        value
        for batch in second
        for value in batch["record_id"].tolist()
    ]

    assert first_order == second_order


def test_different_seeds_change_order():
    first = collect(42)
    second = collect(43)

    first_order = [
        value
        for batch in first
        for value in batch["record_id"].tolist()
    ]
    second_order = [
        value
        for batch in second
        for value in batch["record_id"].tolist()
    ]

    assert first_order != second_order


def test_batches_have_expected_sizes():
    batches = collect(42)

    assert [len(batch) for batch in batches] == [5] * 6


def test_empty_chunks_are_ignored():
    chunks = [
        pd.DataFrame(columns=["record_id", "Label"]),
        pd.DataFrame({
            "record_id": [1, 2, 3],
            "Label": ["A", "B", "C"],
        }),
    ]

    batches = list(
        iter_shuffled_batches(
            chunks,
            batch_size=2,
            buffer_size=4,
            random_state=42,
        )
    )

    assert sum(len(batch) for batch in batches) == 3


@pytest.mark.parametrize(
    "batch_size,buffer_size",
    [(0, 10), (10, 5), (-1, 10)],
)
def test_invalid_sizes_are_rejected(batch_size, buffer_size):
    with pytest.raises(ValueError):
        list(
            iter_shuffled_batches(
                make_chunks(),
                batch_size=batch_size,
                buffer_size=buffer_size,
                random_state=42,
            )
        )
