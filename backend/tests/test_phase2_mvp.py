from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.ingest.chunker import chunk_text_by_tokens
from app.services.ingest.loaders import sanitize_filename


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr("app.main.settings.db_path", tmp_path / "test.db")
    monkeypatch.setattr("app.main.settings.data_dir", tmp_path / "data")
    monkeypatch.setattr("app.main.settings.models_dir", tmp_path / "models")
    return TestClient(create_app())


def test_defect1_3_students_regression(tmp_path: Path, monkeypatch) -> None:
    """Defect 1: 'There are 3 students.' against 'Semester 3. Total students: 60.' must be flagged."""
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "There are 3 students.",
                "source_context": ["Semester 3. Total students: 60."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["reliability_score"] <= 0.35
        assert len(data["flagged_spans"]) >= 1
        assert data["claims"][0]["status"] == "CONTRADICTED"
        assert data["claims"][0]["suggested_correction"] == "60"
        assert data["recommendation"] in {"HUMAN_REVIEW", "REJECT"}


def test_numeric_entity_unit_binding_60_computers(tmp_path: Path, monkeypatch) -> None:
    """Number must match the same entity/unit, not just appear anywhere in evidence."""
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "The lab has 60 computers.",
                "source_context": ["Semester 3 has 60 students. The lab has 20 computers."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["claims"][0]["status"] == "CONTRADICTED"
        assert data["claims"][0]["suggested_correction"] == "20"
        assert data["verdict"] != "trustworthy"
        assert data["recommendation"] in {"HUMAN_REVIEW", "REJECT"}
        assert len(data["flagged_spans"]) >= 1


def test_negation_does_not_open_on_weekdays(tmp_path: Path, monkeypatch) -> None:
    """API test for negation contradiction: 'does not open on weekdays'."""
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "The library does not open on weekdays.",
                "source_context": ["The library opens at 8 AM on weekdays."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["claims"][0]["status"] == "CONTRADICTED"
        assert data["verdict"] != "trustworthy"
        assert data["recommendation"] in {"HUMAN_REVIEW", "REJECT"}
        assert data["reliability_score"] <= 0.35


def test_defect2_token_chunking_with_provenance() -> None:
    """Defect 2: Large text is split into ~200-token overlapping chunks with char offsets."""
    words = [f"word{i}" for i in range(450)]
    text = " ".join(words)
    chunks = chunk_text_by_tokens(
        text=text,
        source="syllabus.txt",
        file_type="TXT",
        target_tokens=200,
        overlap_tokens=40,
    )
    assert len(chunks) >= 3
    assert chunks[0].char_start == 0
    assert chunks[1].char_start < chunks[0].char_end  # overlap preserved
    for c in chunks:
        assert text[c.char_start : c.char_end].strip() == c.text


def test_defect3_topical_similarity_does_not_imply_truth(tmp_path: Path, monkeypatch) -> None:
    """Defect 3: High lexical/topical overlap with a negated or wrong-year claim must fail."""
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "The university was not founded in 1995.",
                "source_context": ["The university was founded in 1995 in Chennai."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["claims"][0]["status"] == "CONTRADICTED"
        assert len(data["flagged_spans"]) == 1


def test_defect4_workspace_isolation_sanitization_dedup_delete(tmp_path: Path, monkeypatch) -> None:
    """Defect 4: Workspace isolation, filename sanitization, SHA-256 dedup, and delete."""
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"

    with _make_client(tmp_path, monkeypatch) as client:
        content = b"Python 3.11 is used in the backend service."
        r1 = client.post(
            "/api/v1/sources",
            files={"file": ("../../notes.txt", content, "text/plain")},
            data={"workspace_id": "ws_alpha", "trust_tier": "verified"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["deduplicated"] is False
        assert d1["source"]["original_filename"] == "notes.txt"
        source_id = d1["source"]["id"]

        # Re-uploading identical content in same workspace deduplicates
        r2 = client.post(
            "/api/v1/sources",
            files={"file": ("notes_copy.txt", content, "text/plain")},
            data={"workspace_id": "ws_alpha"},
        )
        assert r2.status_code == 200
        assert r2.json()["deduplicated"] is True

        # Other workspace does not see ws_alpha's source
        other_list = client.get("/api/v1/sources", params={"workspace_id": "ws_beta"}).json()
        assert other_list["sources"] == []

        # Delete works and removes from list
        del_resp = client.delete(f"/api/v1/sources/{source_id}", params={"workspace_id": "ws_alpha"})
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        alpha_list = client.get("/api/v1/sources", params={"workspace_id": "ws_alpha"}).json()
        assert alpha_list["sources"] == []


def test_no_evidence_returns_unverifiable(tmp_path: Path, monkeypatch) -> None:
    """No evidence -> UNVERIFIABLE, verdict='partially_reliable', recommendation='HUMAN_REVIEW'."""
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={"response_text": "Jupiter has 95 confirmed moons."},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"] == "partially_reliable"
        assert data["verifiability"] == "unverifiable"
        assert data["recommendation"] == "HUMAN_REVIEW"
        assert data["claims"][0]["status"] == "UNVERIFIABLE"


def test_opinion_claim_is_not_flagged_as_contradicted(tmp_path: Path, monkeypatch) -> None:
    with _make_client(tmp_path, monkeypatch) as client:
        resp = client.post(
            "/api/v1/verify",
            json={
                "response_text": "In my opinion, Python is the best language for this task.",
                "source_context": ["The project uses Python 3.11."],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["claims"][0]["claim_type"] == "opinion"
        assert data["flagged_spans"] == []
