
from pathlib import Path
import csv
import pandas as pd

DATA_DIR = Path("data/raw/cic-ids2017")
CHUNK_SIZE = 100_000

print("=== FULL DUPLICATE COLUMN VERIFICATION ===")

for path in sorted(DATA_DIR.glob("*.csv")):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))

    positions = [
        i for i, name in enumerate(headers)
        if name.strip() == "Fwd Header Length"
    ]

    print(f"\n{path.name}")

    if len(positions) != 2:
        print(f"UNEXPECTED: found {len(positions)} occurrences")
        continue

    identical = True
    rows_checked = 0

    for chunk in pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=positions,
        chunksize=CHUNK_SIZE,
    ):
        if not chunk.iloc[:, 0].equals(chunk.iloc[:, 1]):
            identical = False
            print("Mismatch detected near row:", rows_checked)
            break

        rows_checked += len(chunk)

    print("Rows checked:", rows_checked)
    print("Entire columns identical:", identical)

print("\nAudit complete. No files were modified.")
