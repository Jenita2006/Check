from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.db import get_db_connection
from app.core.logging import get_logger
from app.core.thresholds import thresholds
from app.schemas.ask import AskRequest, AskResponse
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.ingest.service import IngestionService
from app.services.qa.generator import AnswerGenerator
from app.services.retrieval.hybrid import HybridRetriever
from app.services.sql.service import SQLQAService, is_sql_question
from app.services.verify.service import VerificationService

logger = get_logger(__name__)

ABSTAIN_MESSAGE = (
    "I could not find sufficient supporting evidence in your uploaded sources to answer this question reliably."
)
_QA_STOPWORDS = frozenset(
    {"what", "when", "where", "which", "who", "whom", "whose", "why", "how", "is", "are", "was", "were", "the", "a", "an", "in", "on", "at", "of", "for", "to", "from", "by", "with", "and", "or", "many", "much"}
)
_QA_TOKEN_RE = re.compile(r"[a-z0-9]+")


class QAService:
    """Document & Database Q&A service that always verifies answers before returning."""

    def __init__(
        self,
        ingestion_service: IngestionService,
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        verify_service: VerificationService,
        db_path: Path | None = None,
    ) -> None:
        self.ingestion_service = ingestion_service
        self.retriever = retriever
        self.generator = generator
        self.verify_service = verify_service
        self.db_path = db_path
        self.sql_service = SQLQAService(ingestion_service.data_dir)

    def _retrieve_for_question(self, request: AskRequest) -> tuple[list[dict[str, Any]], float]:
        chunks = self.ingestion_service.get_workspace_chunks(request.workspace_id)
        if not chunks:
            return [], 0.0
        top_chunks = self.retriever.search_chunks(
            request.question,
            chunks,
            top_k=thresholds.retrieval.top_k_rerank,
        )
        best_score = float(top_chunks[0].get("retrieval_score", 0.0)) if top_chunks else 0.0
        return top_chunks, best_score

    def _has_sufficient_evidence(
        self,
        question: str,
        top_chunks: list[dict[str, Any]],
        best_score: float,
    ) -> bool:
        if not top_chunks:
            return False
        if best_score >= thresholds.retrieval.min_evidence_score:
            return True

        # Tabular/form PDFs (e.g. marksheets, invoices) get depressed MS-MARCO reranker logits.
        # Accept when whole-word question terms match a retrieved chunk and dense similarity agrees.
        q_tokens = {t for t in _QA_TOKEN_RE.findall(question.lower()) if t not in _QA_STOPWORDS and len(t) >= 2}
        if not q_tokens:
            return False

        best_overlap = 0.0
        for chunk in top_chunks:
            c_tokens = set(_QA_TOKEN_RE.findall(str(chunk.get("text", "")).lower()))
            overlap = len(q_tokens & c_tokens) / len(q_tokens)
            if overlap > best_overlap:
                best_overlap = overlap

        if best_overlap < 0.5:
            return False

        registry = getattr(self.retriever, "registry", None)
        if registry is not None and getattr(registry, "embedder", None) is not None:
            q_emb = registry.encode([question])
            c_embs = registry.encode([str(c.get("text", "")) for c in top_chunks])
            if q_emb is not None and c_embs is not None:
                max_cos = float((c_embs @ q_emb.T).max())
                return max_cos >= 0.55

        return best_score >= 0.05

    def _record_knowledge_gap(self, workspace_id: str, question: str, best_score: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO knowledge_gaps (id, workspace_id, question, best_score, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), workspace_id, question, best_score, now),
            )

    def ask(self, request: AskRequest) -> AskResponse:
        if is_sql_question(request.question):
            tables = self.sql_service.list_tables(request.workspace_id)
            if tables:
                sql_query, high_conf = self.sql_service.synthesize_sql(request.question, tables)
                if sql_query:
                    rows = self.sql_service.execute_readonly(request.workspace_id, sql_query)
                    answer = self.sql_service.render_answer(rows)
                    row_ctx = [", ".join(f"{k}: {v}" for k, v in r.items()) for r in rows] or ["Query returned 0 rows."]
                    verification = self.verify_service.verify(
                        VerifyRequest(
                            response_text=answer,
                            source_context=row_ctx,
                            workspace_id=request.workspace_id,
                        )
                    )
                    if not high_conf and verification.recommendation == "ACCEPT":
                        verification.recommendation = "HUMAN_REVIEW"
                    return AskResponse(
                        question=request.question,
                        answer=answer,
                        abstained=False,
                        mode="sql",
                        evidence=[{"source_name": "sqlite_tabular", "text": c} for c in row_ctx],
                        sql_query=sql_query,
                        sql_rows=rows,
                        verification=verification,
                    )

        top_chunks, best_score = self._retrieve_for_question(request)

        if not self._has_sufficient_evidence(request.question, top_chunks, best_score):
            self._record_knowledge_gap(request.workspace_id, request.question, best_score)
            verification = VerifyResponse(
                reliability_score=0.5,
                hallucination_probability=0.5,
                verdict="partially_reliable",
                flagged_spans=[],
                recommendation="HUMAN_REVIEW",
                verifiability="unverifiable",
                calibrated=self.verify_service.registry.calibrator is not None,
                latency_ms=0.0,
                report_id=str(uuid.uuid4()),
            )
            logger.info(
                "qa_abstained",
                workspace_id=request.workspace_id,
                best_score=best_score,
            )
            return AskResponse(
                question=request.question,
                answer=ABSTAIN_MESSAGE,
                abstained=True,
                mode="abstained",
                evidence=[],
                verification=verification,
            )

        draft_answer = self.generator.generate(request.question, top_chunks)
        verification = self.verify_service.verify(
            VerifyRequest(
                response_text=draft_answer,
                source_context=[c["text"] for c in top_chunks],
                workspace_id=request.workspace_id,
            )
        )
        return AskResponse(
            question=request.question,
            answer=draft_answer,
            abstained=False,
            mode="documents",
            evidence=top_chunks,
            verification=verification,
        )

    def stream_ask(self, request: AskRequest) -> Iterator[str]:
        """Yield SSE events: draft tokens first, then final verification payload."""
        top_chunks, best_score = self._retrieve_for_question(request)
        if not self._has_sufficient_evidence(request.question, top_chunks, best_score):
            resp = self.ask(request)
            yield f"event: draft\ndata: {json.dumps({'token': resp.answer})}\n\n"
            yield f"event: verification\ndata: {json.dumps(resp.model_dump())}\n\n"
            return

        tokens: list[str] = []
        for tok in self.generator.stream_generate(request.question, top_chunks):
            tokens.append(tok)
            yield f"event: draft\ndata: {json.dumps({'token': tok})}\n\n"

        full_answer = "".join(tokens).strip()
        verification = self.verify_service.verify(
            VerifyRequest(
                response_text=full_answer,
                source_context=[c["text"] for c in top_chunks],
                workspace_id=request.workspace_id,
            )
        )
        final_resp = AskResponse(
            question=request.question,
            answer=full_answer,
            abstained=False,
            mode="documents",
            evidence=top_chunks,
            verification=verification,
        )
        yield f"event: verification\ndata: {json.dumps(final_resp.model_dump())}\n\n"
