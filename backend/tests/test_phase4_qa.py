import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_ask_abstains_and_records_knowledge_gap(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test.db"
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/ask",
            json={"question": "What is the grading rubric?", "workspace_id": "ws_gap"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is True
        assert data["mode"] == "abstained"
        assert data["verification"]["verifiability"] == "unverifiable"
        assert data["verification"]["recommendation"] == "HUMAN_REVIEW"

        with sqlite3.connect(db_file) as conn:
            row = conn.execute(
                "SELECT question FROM knowledge_gaps WHERE workspace_id = ?",
                ("ws_gap",),
            ).fetchone()
            assert row is not None
            assert row[0] == "What is the grading rubric?"


def test_ask_documents_returns_verified_answer(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        client.post(
            "/api/v1/sources",
            files={
                "file": (
                    "course.txt",
                    b"Semester 3 has 60 students enrolled in Machine Learning.",
                    "text/plain",
                )
            },
            data={"workspace_id": "ws_doc", "trust_tier": "verified"},
        )
        resp = client.post(
            "/api/v1/ask",
            json={"question": "How many students are enrolled in Semester 3?", "workspace_id": "ws_doc"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is False
        assert data["mode"] == "documents"
        assert "60" in data["answer"]
        assert "[1]" in data["answer"]
        assert len(data["evidence"]) >= 1
        assert data["verification"]["verdict"] == "trustworthy"


def test_ask_stream_emits_draft_then_verification(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        client.post(
            "/api/v1/sources",
            files={"file": ("facts.txt", b"The library opens at 8 AM on weekdays.", "text/plain")},
            data={"workspace_id": "ws_stream"},
        )
        resp = client.post(
            "/api/v1/ask/stream",
            json={"question": "When does the library open?", "workspace_id": "ws_stream"},
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: draft" in body
        assert "event: verification" in body
        assert body.index("event: draft") < body.index("event: verification")
