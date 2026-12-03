
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_valid_csv_upload():
    content = (
        b"Flow Duration,Packets,Label\n"
        b"1200,10,BENIGN\n"
        b"3500,25,ATTACK\n"
    )

    response = client.post(
        "/datasets/validate",
        files={"file": ("test.csv", content, "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "validated"
    assert response.json()["row_count"] == 2
    assert response.json()["column_count"] == 3


def test_reject_non_csv_file():
    response = client.post(
        "/datasets/validate",
        files={"file": ("test.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_reject_empty_file():
    response = client.post(
        "/datasets/validate",
        files={"file": ("empty.csv", b"", "text/csv")},
    )

    assert response.status_code == 400


def test_reject_duplicate_columns():
    content = b"Packets,Packets,Label\n10,20,BENIGN\n"

    response = client.post(
        "/datasets/validate",
        files={"file": ("duplicate.csv", content, "text/csv")},
    )

    assert response.status_code == 400


def test_reject_inconsistent_rows():
    content = b"Packets,Label\n10,BENIGN,EXTRA\n"

    response = client.post(
        "/datasets/validate",
        files={"file": ("invalid.csv", content, "text/csv")},
    )

    assert response.status_code == 400
