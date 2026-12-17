from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.sql.service import validate_select_sql


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_sql_validation_blocks_writes_and_multi_statements() -> None:
    assert validate_select_sql("SELECT COUNT(*) FROM students").valid is True
    assert validate_select_sql("DROP TABLE students").valid is False
    assert validate_select_sql("SELECT 1; DELETE FROM students").valid is False
    assert validate_select_sql("SELECT * FROM sqlite_master").valid is False
    assert validate_select_sql("PRAGMA table_info(students)").valid is False


def test_csv_sql_qa_pipeline(tmp_path: Path, monkeypatch) -> None:
    csv_bytes = b"name,semester,score\nAlice,3,90\nBob,3,80\nCara,2,85\n"
    with _make_client(tmp_path, monkeypatch) as client:
        up = client.post(
            "/api/v1/sources",
            files={"file": ("students.csv", csv_bytes, "text/csv")},
            data={"workspace_id": "ws_sql"},
        )
        assert up.status_code == 200

        resp = client.post(
            "/api/v1/ask",
            json={"question": "How many rows in students?", "workspace_id": "ws_sql"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "sql"
        assert "3" in data["answer"]
        assert "SELECT COUNT(*)" in data["sql_query"]
        assert data["sql_rows"] == [{"count": 3}]
