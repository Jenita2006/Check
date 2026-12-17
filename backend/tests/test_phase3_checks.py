from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_self_contradiction_flagged(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "The lab has 20 computers. Actually, the lab has 12 computers.",
                "source_context": ["The lab has 20 computers."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert any(fs.get("check") == "self_contradiction" for fs in data["flagged_spans"])
        assert data["reliability_score"] <= 0.35


def test_citation_not_found_offline(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "According to (Doe, 2023), neural networks converge faster.",
                "source_context": ["Standard gradient descent converges on convex losses."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert any(fs.get("check") == "citation_not_found" for fs in data["flagged_spans"])
        assert "not found in trusted sources" in data["flagged_spans"][0]["reason"].lower()


def test_citation_fabricated_positive_proof(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "Quantum computing uses qubits according to (Smith, 2024).",
                "source_context": ["Smith (2024) discusses classical sorting algorithms and arrays."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert any(fs.get("check") == "citation_fabricated" for fs in data["flagged_spans"])
        assert "does not contain" in data["flagged_spans"][0]["reason"].lower()
