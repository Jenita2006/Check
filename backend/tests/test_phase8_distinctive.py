from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_evidence_passport_and_lms_gate(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        # LMS gate blocks contradicted answer
        blocked = client.post(
            "/api/v1/lms/gate",
            json={
                "response_text": "There are 3 students.",
                "source_context": ["Semester 3. Total students: 60."],
            },
        )
        assert blocked.status_code == 200
        b_data = blocked.json()
        assert b_data["released_to_learner"] is False
        assert b_data["routed_to"] == "educator_review_queue"
        report_id = b_data["verification"]["report_id"]

        # Evidence passport export
        passport = client.get(f"/api/v1/reports/{report_id}/passport")
        assert passport.status_code == 200
        p_data = passport.json()
        assert p_data["report_id"] == report_id
        assert "exported_at" in p_data
        assert "claims" in p_data


def test_stress_test_and_source_conflict_radar(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        st = client.post(
            "/api/v1/stress-test",
            json={
                "response_text": "There are 60 students in Semester 3.",
                "source_context": ["Semester 3. Total students: 60."],
            },
        )
        assert st.status_code == 200
        results = st.json()["results"]
        assert len(results) == 3
        assert all(r["caught"] is True for r in results)

        # Upload two conflicting sources
        client.post(
            "/api/v1/sources",
            files={"file": ("doc1.txt", b"Total students in Semester 3: 60.", "text/plain")},
            data={"workspace_id": "ws_conf"},
        )
        client.post(
            "/api/v1/sources",
            files={"file": ("doc2.txt", b"Total students in Semester 3: 45.", "text/plain")},
            data={"workspace_id": "ws_conf"},
        )
        conf = client.get("/api/v1/conflicts", params={"workspace_id": "ws_conf"})
        assert conf.status_code == 200
        assert len(conf.json()["conflicts"]) >= 1
