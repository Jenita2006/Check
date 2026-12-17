from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.db import get_db_connection
from app.schemas.verify import VerifyRequest
from app.services.ingest.service import IngestionService
from app.services.report.service import ReportReviewService
from app.services.verify.rules import check_rules
from app.services.verify.service import VerificationService

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of"}


def build_evidence_passport(
    report_id: str,
    report_service: ReportReviewService,
    ingestion_service: IngestionService,
    models_dir: Path,
) -> dict[str, Any] | None:
    report = report_service.get_report(report_id)
    if report is None:
        return None

    sources = ingestion_service.list_sources(report.workspace_id)
    manifest_path = models_dir / "manifest.json"
    model_versions: dict[str, Any] = {}
    if manifest_path.exists():
        model_versions = json.loads(manifest_path.read_text(encoding="utf-8")).get("models", {})

    return {
        "passport_version": "1.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "report_id": report.id,
        "workspace_id": report.workspace_id,
        "verdict": report.verdict,
        "recommendation": report.recommendation,
        "reliability_score": report.reliability_score,
        "hallucination_probability": report.hallucination_probability,
        "claims": report.payload.get("claims", []),
        "flagged_spans": report.payload.get("flagged_spans", []),
        "source_hashes": [
            {
                "id": s.id,
                "filename": s.original_filename,
                "sha256": s.content_hash,
                "trust_tier": s.trust_tier,
            }
            for s in sources
        ],
        "model_versions": model_versions,
        "app_version": settings.app_version,
    }


def run_stress_test(
    response_text: str,
    source_context: list[str],
    verify_service: VerificationService,
) -> list[dict[str, Any]]:
    """Perturb response_text (number, negation, fake citation) and run real verification."""
    cases: list[tuple[str, str]] = []

    # 1. Alter first number if present, else append a wrong number
    num_match = re.search(r"\b(\d+)\b", response_text)
    if num_match:
        orig_n = int(num_match.group(1))
        alt_n = orig_n + 7 if orig_n != 3 else 99
        cases.append(("number_perturbation", re.sub(r"\b\d+\b", str(alt_n), response_text, count=1)))
    else:
        cases.append(("number_perturbation", f"{response_text.rstrip('.')} with 999 items."))

    # 2. Negate first verb
    negated = re.sub(r"\b(is|are|was|were|has|have)\b", r"\1 not", response_text, count=1, flags=re.IGNORECASE)
    if negated == response_text:
        negated = f"It is not true that {response_text}"
    cases.append(("negation_perturbation", negated))

    # 3. Add fake citation
    cases.append(("fake_citation", f"{response_text.rstrip('.')} according to (Phantom, 2099)."))

    results: list[dict[str, Any]] = []
    for kind, perturbed in cases:
        res = verify_service.verify(
            VerifyRequest(response_text=perturbed, source_context=source_context),
            persist=False,
        )
        caught = len(res.flagged_spans) > 0 or res.verdict != "trustworthy"
        results.append(
            {
                "perturbation": kind,
                "perturbed_text": perturbed,
                "caught": caught,
                "verdict": res.verdict,
                "reliability_score": res.reliability_score,
                "flagged_spans": [fs.model_dump() for fs in res.flagged_spans],
            }
        )
    return results


def detect_source_conflicts(
    workspace_id: str,
    ingestion_service: IngestionService,
) -> list[dict[str, Any]]:
    """Warn when two different sources in a workspace disagree on numbers/dates/negation."""
    chunks = ingestion_service.get_workspace_chunks(workspace_id)
    conflicts: list[dict[str, Any]] = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            ca, cb = chunks[i], chunks[j]
            if ca["source_id"] == cb["source_id"]:
                continue
            wa = {w.lower() for w in _WORD_RE.findall(ca["text"])} - _STOPWORDS
            wb = {w.lower() for w in _WORD_RE.findall(cb["text"])} - _STOPWORDS
            if len(wa & wb) < 2:
                continue
            res = check_rules(ca["text"], cb["text"])
            if res.contradicted:
                conflicts.append(
                    {
                        "source_a": ca["source_name"],
                        "source_b": cb["source_name"],
                        "text_a": ca["text"],
                        "text_b": cb["text"],
                        "reason": res.reason,
                    }
                )
    return conflicts


def list_knowledge_gaps(workspace_id: str, db_path: Path | None) -> list[dict[str, Any]]:
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, workspace_id, question, best_score, created_at
            FROM knowledge_gaps
            WHERE workspace_id = ?
            ORDER BY created_at DESC
            """,
            (workspace_id,),
        ).fetchall()
    return [dict(r) for r in rows]
