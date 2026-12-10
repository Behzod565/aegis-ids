import csv
import io
import json
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

router = APIRouter(prefix="/datasets", tags=["datasets"])

MAX_FILE_SIZE = 10 * 1024 * 1024
PREVIEW_LIMIT = 5


@router.get("/summary")
def get_dataset_summary():
    project_root = Path(__file__).resolve().parents[3]

    manifest_path = project_root / "data/processed/cic-ids2017/preprocessing_manifest.json"
    split_path = project_root / "data/processed/splits/split_report.json"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(split_path.read_text(encoding="utf-8"))

        csv_path = project_root / "data/processed/cic-ids2017" / manifest["files"][0]["file"]

        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            columns = next(csv.reader(file))

        classes = {
            label
            for item in manifest["files"]
            for label in item["normalized_labels"]
        }

        splits = report["splits"]

        return {
            "dataset": manifest["dataset"],
            "total_records": manifest["total_rows_after"],
            "processed_files": len(manifest["files"]),
            "feature_count": len(columns) - 1,
            "class_count": len(classes),
            "attack_class_count": len(classes - {"BENIGN"}),
            "classes": sorted(classes),
            "splits": {
                name: splits[name]["records"]
                for name in ("train", "validation", "test")
            },
            "split_method": report["method"],
            "random_state": report["random_state"],
            "audit": report["audit"],
            "integrity": splits["integrity"],
        }

    except (OSError, KeyError, ValueError, IndexError, TypeError):
        raise HTTPException(
            status_code=503,
            detail="Dataset metadata is unavailable or invalid.",
        )


@router.post("/validate")
async def validate_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB limit.")

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="CSV must use UTF-8 encoding.")

    try:
        reader = csv.reader(io.StringIO(text))
        headers = next(reader, None)

        if not headers or not any(h.strip() for h in headers):
            raise HTTPException(status_code=400, detail="CSV has no valid header row.")

        headers = [h.strip() for h in headers]

        if any(not h for h in headers):
            raise HTTPException(status_code=400, detail="CSV contains an empty column name.")

        if len(set(h.lower() for h in headers)) != len(headers):
            raise HTTPException(status_code=400, detail="CSV contains duplicate column names.")

        row_count = 0
        preview = []

        for row in reader:
            if not row or not any(value.strip() for value in row):
                continue

            if len(row) != len(headers):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid row structure near record {row_count + 1}.",
                )

            row_count += 1

            if len(preview) < PREVIEW_LIMIT:
                preview.append(dict(zip(headers, row)))

        if row_count == 0:
            raise HTTPException(
                status_code=400,
                detail="CSV contains headers but no data records.",
            )

    except csv.Error:
        raise HTTPException(status_code=400, detail="Unable to parse the CSV file.")

    return {
        "status": "validated",
        "filename": file.filename,
        "file_size_bytes": len(content),
        "row_count": row_count,
        "column_count": len(headers),
        "columns": headers,
        "preview": preview,
    }
