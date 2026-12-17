import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.db import get_db_connection
from app.core.logging import get_logger
from app.schemas.verify import VerifyRequest, VerifyResponse

logger = get_logger(__name__)


class VerificationService:
    """Phase 1 baseline verification service.

    Full claim splitting, retrieval, NLI, rule checks, span detection, and
    calibrated scoring are added in Phases 2, 3, and 5. In Phase 1, requests
    with no active verification pipeline return an honest UNVERIFIABLE state
    (verdict='partially_reliable', verifiability='unverifiable',
    recommendation='HUMAN_REVIEW') and persist an audit report in SQLite.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        start = time.perf_counter()
        report_id = str(uuid.uuid4())
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response = VerifyResponse(
            reliability_score=0.5,
            hallucination_probability=0.5,
            verdict="partially_reliable",
            flagged_spans=[],
            confidence=None,
            factual_consistency=None,
            semantic_correctness=None,
            source_credibility=None,
            claims=[],
            recommendation="HUMAN_REVIEW",
            verifiability="unverifiable",
            calibrated=False,
            latency_ms=latency_ms,
            report_id=report_id,
        )

        self._persist_report(request.workspace_id, response)
        logger.info(
            "verify_completed",
            report_id=report_id,
            workspace_id=request.workspace_id,
            verdict=response.verdict,
            recommendation=response.recommendation,
            latency_ms=latency_ms,
        )
        return response

    def _persist_report(self, workspace_id: str, response: VerifyResponse) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    id, workspace_id, endpoint, reliability_score,
                    hallucination_probability, verdict, recommendation,
                    verifiability, payload_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.report_id,
                    workspace_id,
                    "/api/v1/verify",
                    response.reliability_score,
                    response.hallucination_probability,
                    response.verdict,
                    response.recommendation,
                    response.verifiability,
                    json.dumps(response.model_dump()),
                    response.latency_ms,
                    now,
                ),
            )
