import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings
from app.core.db import get_db_connection
from app.core.logging import get_logger
from app.schemas.sources import SourceRecord, SourceUploadResponse
from app.services.ingest.loaders import (
    SUPPORTED_EXTENSIONS,
    compute_sha256,
    load_and_chunk_file,
    sanitize_filename,
)

logger = get_logger(__name__)


class IngestionService:
    """Workspace-isolated document ingestion, deduplication, and deletion."""

    def __init__(self, data_dir: Path | None = None, db_path: Path | None = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        self.db_path = db_path or settings.db_path

    def _workspace_dir(self, workspace_id: str) -> Path:
        safe_ws = "".join(c for c in workspace_id if c.isalnum() or c in ("-", "_")) or "default"
        path = self.data_dir / "workspaces" / safe_ws
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ingest_bytes(
        self,
        raw_bytes: bytes,
        original_filename: str,
        workspace_id: str = "default",
        trust_tier: str = "standard",
    ) -> SourceUploadResponse:
        if not raw_bytes:
            raise ValueError("Uploaded file is empty")
        if len(raw_bytes) > settings.max_upload_bytes:
            raise ValueError("Uploaded file exceeds maximum allowed size")
        if trust_tier not in ("verified", "standard", "unverified"):
            raise ValueError("Invalid trust_tier")

        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {ext}")

        content_hash = compute_sha256(raw_bytes)

        with get_db_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM sources WHERE workspace_id = ? AND content_hash = ?",
                (workspace_id, content_hash),
            ).fetchone()
            if existing is not None:
                return SourceUploadResponse(
                    source=self._row_to_record(existing),
                    deduplicated=True,
                )

        source_id = str(uuid.uuid4())
        ws_dir = self._workspace_dir(workspace_id)
        stored_filename = f"{source_id[:8]}_{safe_name}"
        stored_path = ws_dir / stored_filename
        stored_path.write_bytes(raw_bytes)

        try:
            chunks = load_and_chunk_file(stored_path, display_name=safe_name)
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

        if ext == ".csv":
            from app.services.sql.service import SQLQAService

            SQLQAService(self.data_dir).load_csv_into_sqlite(stored_path, safe_name, workspace_id)

        now = datetime.now(timezone.utc).isoformat()
        file_type = ext.lstrip(".").upper()

        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    id, workspace_id, filename, original_filename, file_type,
                    content_hash, trust_tier, chunk_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    workspace_id,
                    stored_filename,
                    safe_name,
                    file_type,
                    content_hash,
                    trust_tier,
                    len(chunks),
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, source_id, workspace_id, source_name, file_type,
                    chunk_index, page, row_num, char_start, char_end, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(uuid.uuid4()),
                        source_id,
                        workspace_id,
                        c.source,
                        c.file_type,
                        c.chunk_index,
                        c.page,
                        c.row,
                        c.char_start,
                        c.char_end,
                        c.text,
                    )
                    for c in chunks
                ],
            )

        logger.info(
            "source_ingested",
            source_id=source_id,
            workspace_id=workspace_id,
            file_type=file_type,
            chunk_count=len(chunks),
        )
        return SourceUploadResponse(
            source=SourceRecord(
                id=source_id,
                workspace_id=workspace_id,
                filename=stored_filename,
                original_filename=safe_name,
                file_type=file_type,
                content_hash=content_hash,
                trust_tier=trust_tier,  # type: ignore[arg-type]
                chunk_count=len(chunks),
                created_at=now,
            ),
            deduplicated=False,
        )

    def list_sources(self, workspace_id: str = "default") -> list[SourceRecord]:
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM sources WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete_source(self, source_id: str, workspace_id: str = "default") -> bool:
        with get_db_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT filename FROM sources WHERE id = ? AND workspace_id = ?",
                (source_id, workspace_id),
            ).fetchone()
            if row is None:
                return False
            filename = row["filename"]
            conn.execute(
                "DELETE FROM sources WHERE id = ? AND workspace_id = ?",
                (source_id, workspace_id),
            )
        file_path = self._workspace_dir(workspace_id) / filename
        file_path.unlink(missing_ok=True)
        logger.info("source_deleted", source_id=source_id, workspace_id=workspace_id)
        return True

    def get_workspace_chunks(self, workspace_id: str = "default") -> list[dict]:
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.*, s.trust_tier, s.content_hash
                FROM chunks c
                JOIN sources s ON c.source_id = s.id
                WHERE c.workspace_id = ?
                ORDER BY s.created_at, c.chunk_index
                """,
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SourceRecord:
        return SourceRecord(
            id=row["id"],
            workspace_id=row["workspace_id"],
            filename=row["filename"],
            original_filename=row["original_filename"],
            file_type=row["file_type"],
            content_hash=row["content_hash"],
            trust_tier=row["trust_tier"],
            chunk_count=row["chunk_count"],
            created_at=row["created_at"],
        )
