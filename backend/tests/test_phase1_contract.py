import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.db import init_db
from app.main import create_app


def test_health_endpoint(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test.db"
    monkeypatch.setattr("app.main.settings.db_path", db_file)
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path)
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")

    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["offline_mode"] is True
        assert data["calibration_status"] == "uncalibrated"
        assert isinstance(data["models_loaded"], dict)


def test_verify_contract_and_persistence(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test.db"
    monkeypatch.setattr("app.main.settings.db_path", db_file)
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path)
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")

    app = create_app()
    with TestClient(app) as client:
        payload = {
            "response_text": "There are 3 students in the class.",
            "source_context": ["Semester 3. Total students: 60."],
        }
        resp = client.post("/api/v1/verify", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        # Required contract fields
        assert 0.0 <= data["reliability_score"] <= 1.0
        assert 0.0 <= data["hallucination_probability"] <= 1.0
        assert data["verdict"] in {
            "trustworthy",
            "partially_reliable",
            "misleading",
            "fabricated",
        }
        assert isinstance(data["flagged_spans"], list)
        assert data["recommendation"] in {"ACCEPT", "HUMAN_REVIEW", "REJECT"}
        assert data["report_id"]

        # Verify report persisted in SQLite
        with sqlite3.connect(db_file) as conn:
            row = conn.execute(
                "SELECT id, verdict FROM reports WHERE id = ?",
                (data["report_id"],),
            ).fetchone()
            assert row is not None
            assert row[0] == data["report_id"]


def test_verify_rejects_blank_response(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test.db"
    init_db(db_file)
    monkeypatch.setattr("app.main.settings.db_path", db_file)
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path)
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")

    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/api/v1/verify", json={"response_text": "   "})
        assert resp.status_code == 422
