import argparse
import hashlib
import json
import sqlite3
import csv
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed/cic-ids2017")
OUTPUT_DIR = Path("data/processed/splits")
DATABASE = OUTPUT_DIR / "group_index.sqlite3"

CHUNK_SIZE = 50_000
RANDOM_STATE = 42


def feature_hash(row):
    values = []

    for value in row:
        if pd.isna(value):
            values.append(None)
        elif isinstance(value, (int, float, np.number)):
            number = float(value)
            values.append(0.0 if number == 0 else number)
        else:
            values.append(str(value))

    payload = json.dumps(
        values,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def build_index(connection):
    connection.execute("""
        CREATE TABLE groups (
            group_hash TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1,
            conflict INTEGER NOT NULL DEFAULT 0,
            split TEXT
        )
    """)

    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(DATA_DIR)

    total = 0

    for path in files:
        print(f"\nProcessing {path.name}")

        for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
            labels = chunk["Label"].astype("string").str.strip()
            features = chunk.drop(columns=["Label"])

            numeric = features.select_dtypes(include="number").columns
            features[numeric] = features[numeric].replace(
                [np.inf, -np.inf], np.nan
            )

            records = []

            for row, label in zip(
                features.itertuples(index=False, name=None),
                labels,
            ):
                if pd.isna(label) or not label:
                    continue

                records.append((feature_hash(row), str(label)))

            connection.executemany("""
                INSERT INTO groups (group_hash, label)
                VALUES (?, ?)
                ON CONFLICT(group_hash) DO UPDATE SET
                    conflict = CASE
                        WHEN groups.label != excluded.label THEN 1
                        ELSE groups.conflict
                    END,
                    count = groups.count + 1
            """, records)

            connection.commit()
            total += len(records)

        print(f"Records processed: {total:,}")

    result = connection.execute("""
        SELECT
            COUNT(*),
            SUM(CASE WHEN conflict = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN conflict = 1 THEN count ELSE 0 END)
        FROM groups
    """).fetchone()

    return {
        "total_records": total,
        "unique_feature_groups": result[0],
        "conflicting_groups": result[1] or 0,
        "conflicting_records": result[2] or 0,
    }


def assign_splits(connection):
    labels = connection.execute("""
        SELECT DISTINCT label
        FROM groups
        WHERE conflict = 0
        ORDER BY label
    """).fetchall()

    for (label,) in labels:
        total_records = connection.execute("""
            SELECT SUM(count)
            FROM groups
            WHERE label = ? AND conflict = 0
        """, (label,)).fetchone()[0]

        groups = connection.execute("""
            SELECT group_hash, count
            FROM groups
            WHERE label = ? AND conflict = 0
            ORDER BY group_hash
        """, (label,))

        seen = 0
        updates = []

        for group_hash, count in groups:
            midpoint = seen + count / 2
            proportion = midpoint / total_records

            if proportion < 0.70:
                split = "train"
            elif proportion < 0.85:
                split = "validation"
            else:
                split = "test"

            updates.append((split, group_hash))
            seen += count

            if len(updates) >= 10_000:
                connection.executemany(
                    "UPDATE groups SET split = ? WHERE group_hash = ?",
                    updates,
                )
                connection.commit()
                updates.clear()

        if updates:
            connection.executemany(
                "UPDATE groups SET split = ? WHERE group_hash = ?",
                updates,
            )
            connection.commit()

        print(f"Assigned: {label}")

    return build_split_report(connection)


def build_split_report(connection):
    report = {}

    for split in ("train", "validation", "test"):
        rows = connection.execute("""
            SELECT label, SUM(count), COUNT(*)
            FROM groups
            WHERE split = ?
            GROUP BY label
            ORDER BY label
        """, (split,)).fetchall()

        report[split] = {
            "records": sum(row[1] for row in rows),
            "groups": sum(row[2] for row in rows),
            "classes": {
                row[0]: {
                    "records": row[1],
                    "groups": row[2],
                }
                for row in rows
            },
        }

    unassigned = connection.execute("""
        SELECT COUNT(*) FROM groups
        WHERE conflict = 0 AND split IS NULL
    """).fetchone()[0]

    report["integrity"] = {
        "unassigned_groups": unassigned,
        "conflicting_groups_excluded": connection.execute(
            "SELECT COUNT(*) FROM groups WHERE conflict = 1"
        ).fetchone()[0],
    }

    return report


def export_assignments(connection):
    path = OUTPUT_DIR / "assignments.csv"

    cursor = connection.execute("""
        SELECT group_hash, label, count, split
        FROM groups
        WHERE conflict = 0
        ORDER BY group_hash
    """)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["group_hash", "label", "count", "split"])

        while True:
            rows = cursor.fetchmany(10_000)
            if not rows:
                break
            writer.writerows(rows)

    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the feature-group database",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.rebuild and DATABASE.exists():
        DATABASE.unlink()

    connection = sqlite3.connect(DATABASE)

    try:
        exists = connection.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'groups'
        """).fetchone()

        if not exists:
            audit = build_index(connection)
        else:
            audit = {
                "unique_feature_groups": connection.execute(
                    "SELECT COUNT(*) FROM groups"
                ).fetchone()[0],
                "conflicting_groups": connection.execute(
                    "SELECT COUNT(*) FROM groups WHERE conflict = 1"
                ).fetchone()[0],
                "conflicting_records": connection.execute(
                    "SELECT COALESCE(SUM(count), 0) FROM groups "
                    "WHERE conflict = 1"
                ).fetchone()[0],
            }

        print("\n=== AUDIT ===")
        print(json.dumps(audit, indent=2))

        print("\n=== ASSIGNING SPLITS ===")
        splits = assign_splits(connection)

        assignments = export_assignments(connection)

        report = {
            "dataset": "CIC-IDS2017",
            "random_state": RANDOM_STATE,
            "method": "Deterministic stratified grouped split",
            "target_proportions": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },
            "audit": audit,
            "splits": splits,
            "assignments_file": assignments,
        }

        report_path = OUTPUT_DIR / "split_report.json"
        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n=== FINAL REPORT ===")
        print(json.dumps(report, indent=2))
        print(f"\nSaved: {report_path}")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
