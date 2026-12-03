
from pathlib import Path
import csv
import json

import pandas as pd


RAW_DIR = Path("data/raw/cic-ids2017")
PROCESSED_DIR = Path("data/processed/cic-ids2017")

LABEL_COLUMN = "Label"
DUPLICATE_COLUMN = "Fwd Header Length"

LABEL_MAPPINGS = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS",
}


def get_duplicate_positions(path: Path, column_name: str):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        headers = next(csv.reader(file))

    return [
        index
        for index, name in enumerate(headers)
        if name.strip() == column_name
    ]


def process_file(path: Path):
    positions = get_duplicate_positions(path, DUPLICATE_COLUMN)

    if len(positions) != 2:
        raise ValueError(
            f"{path.name}: expected exactly two "
            f"'{DUPLICATE_COLUMN}' columns; found {len(positions)}"
        )

    output_path = PROCESSED_DIR / path.name
    chunksize = 100_000

    rows_before = 0
    rows_after = 0
    original_labels = {}
    normalized_labels = {}

    first_chunk = True

    for chunk in pd.read_csv(
        path,
        encoding="utf-8-sig",
        chunksize=chunksize,
    ):
        # Pandas renames duplicate headers with suffixes.
        normalized_names = {
        column: column.strip()
        for column in chunk.columns
        }

        duplicate_names = [
        column
        for column, normalized in normalized_names.items()
            if normalized == DUPLICATE_COLUMN
                or normalized == DUPLICATE_COLUMN + ".1"
        ]
        if len(duplicate_names) != 2:
            raise ValueError(
                f"Unexpected duplicate-column parsing in {path.name}"
            )

        if not chunk[duplicate_names[0]].equals(
            chunk[duplicate_names[1]]
        ):
            raise ValueError(
                f"Duplicate columns differ in {path.name}"
            )

        chunk = chunk.drop(columns=[duplicate_names[1]])
        chunk.columns = chunk.columns.str.strip()
        if LABEL_COLUMN not in chunk.columns:
            raise ValueError(f"Missing Label column in {path.name}")

        labels = chunk[LABEL_COLUMN].astype("string").str.strip()

        rows_before += len(chunk)

        for label, count in labels.value_counts(dropna=False).items():
            key = str(label)
            original_labels[key] = original_labels.get(key, 0) + int(count)

        chunk[LABEL_COLUMN] = labels.replace(LABEL_MAPPINGS)

        for label, count in chunk[LABEL_COLUMN].value_counts(dropna=False).items():
            key = str(label)
            normalized_labels[key] = normalized_labels.get(key, 0) + int(count)

        # Remove records without a usable class label.
        chunk = chunk[
            chunk[LABEL_COLUMN].notna()
            & chunk[LABEL_COLUMN].ne("")
        ]

        rows_after += len(chunk)

        chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8",
        )

        first_chunk = False

    return {
        "file": path.name,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicate_column_removed": DUPLICATE_COLUMN,
        "original_labels": original_labels,
        "normalized_labels": normalized_labels,
    }


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {RAW_DIR}")

    files = sorted(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    reports = []

    for path in files:
        print(f"\nProcessing: {path.name}")

        report = process_file(path)
        reports.append(report)

        print(f"Rows before: {report['rows_before']:,}")
        print(f"Rows after:  {report['rows_after']:,}")
        print("Duplicate feature removed successfully.")

    manifest = {
        "dataset": "CIC-IDS2017",
        "processing": {
            "chunk_size": 100_000,
            "duplicate_column_removed": DUPLICATE_COLUMN,
            "label_mappings": LABEL_MAPPINGS,
            "rows_without_labels": "removed",
            "raw_data_modified": False,
        },
        "files": reports,
        "total_rows_before": sum(r["rows_before"] for r in reports),
        "total_rows_after": sum(r["rows_after"] for r in reports),
    }

    manifest_path = PROCESSED_DIR / "preprocessing_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== PREPROCESSING COMPLETE ===")
    print(f"Total rows before: {manifest['total_rows_before']:,}")
    print(f"Total rows after:  {manifest['total_rows_after']:,}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
