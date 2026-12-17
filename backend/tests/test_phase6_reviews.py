from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_report_lookup_and_review_queue_workflow(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        v_resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "There are 3 students.",
                "source_context": ["Semester 3. Total students: 60."],
                "workspace_id": "ws_rev",
            },
        )
        assert v_resp.status_code == 200
        report_id = v_resp.json()["report_id"]

        # Report retrieval
        rep = client.get(f"/api/v1/reports/{report_id}")
        assert rep.status_code == 200
        assert rep.json()["id"] == report_id

        # Auto-enqueued in review queue
        rev_list = client.get("/api/v1/reviews", params={"workspace_id": "ws_rev", "status": "pending"})
        assert rev_list.status_code == 200
        reviews = rev_list.json()["reviews"]
        assert len(reviews) == 1
        review_id = reviews[0]["id"]
        assert reviews[0]["report_id"] == report_id

        # Submit educator decision
        dec = client.post(
            f"/api/v1/reviews/{review_id}",
            json={
                "decision": "edited",
                "notes": "Corrected student count to 60.",
                "edited_response": "There are 60 students.",
            },
        )
        assert dec.status_code == 200
        assert dec.json()["status"] == "edited"
        assert dec.json()["edited_response"] == "There are 60 students."
