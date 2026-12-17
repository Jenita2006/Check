from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.db import get_db_connection
from app.schemas.reviews import ReportRecord, ReviewDecisionRequest, ReviewItem


class ReportReviewService:
    """Manages audit reports and the human-in-the-loop review queue."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    def get_report(self, report_id: str) -> Optional[ReportRecord]:
        with get_db_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if row is None:
            return None
        return ReportRecord(
            id=row["id"],
            workspace_id=row["workspace_id"],
            endpoint=row["endpoint"],
            reliability_score=row["reliability_score"],
            hallucination_probability=row["hallucination_probability"],
            verdict=row["verdict"],
            recommendation=row["recommendation"],
            verifiability=row["verifiability"],
            payload=json.loads(row["payload_json"]),
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
        )

    def enqueue_if_needed(self, report_id: str, recommendation: str) -> Optional[str]:
        if recommendation == "ACCEPT":
            return None
        review_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO reviews (id, report_id, status, created_at, updated_at)
                VALUES (?, ?, 'pending', ?, ?)
                """,
                (review_id, report_id, now, now),
            )
        return review_id

    def list_reviews(
        self,
        workspace_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[ReviewItem]:
        query = """
            SELECT r.id, r.report_id, rep.workspace_id, rep.verdict,
                   rep.recommendation, rep.reliability_score, r.status,
                   r.reviewer_decision, r.reviewer_notes, r.edited_response,
                   r.created_at, r.updated_at
            FROM reviews r
            JOIN reports rep ON r.report_id = rep.id
            WHERE 1=1
        """
        params: list[str] = []
        if workspace_id:
            query += " AND rep.workspace_id = ?"
            params.append(workspace_id)
        if status:
            query += " AND r.status = ?"
            params.append(status)
        query += " ORDER BY r.created_at DESC"

        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [ReviewItem(**dict(row)) for row in rows]

    def submit_decision(self, review_id: str, payload: ReviewDecisionRequest) -> Optional[ReviewItem]:
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            existing = conn.execute("SELECT id FROM reviews WHERE id = ?", (review_id,)).fetchone()
            if existing is None:
                return None
            conn.execute(
                """
                UPDATE reviews
                SET status = ?, reviewer_decision = ?, reviewer_notes = ?,
                    edited_response = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    payload.decision,
                    payload.decision,
                    payload.notes,
                    payload.edited_response,
                    now,
                    review_id,
                ),
            )
            row = conn.execute(
                """
                SELECT r.id, r.report_id, rep.workspace_id, rep.verdict,
                       rep.recommendation, rep.reliability_score, r.status,
                       r.reviewer_decision, r.reviewer_notes, r.edited_response,
                       r.created_at, r.updated_at
                FROM reviews r
                JOIN reports rep ON r.report_id = rep.id
                WHERE r.id = ?
                """,
                (review_id,),
            ).fetchone()
        return ReviewItem(**dict(row)) if row else None
