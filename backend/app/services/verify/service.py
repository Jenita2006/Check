from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.core.db import get_db_connection
from app.core.logging import get_logger
from app.core.thresholds import thresholds
from app.schemas.verify import ClaimResult, FlaggedSpan, VerifyRequest, VerifyResponse
from app.services.ingest.chunker import chunk_text_by_tokens
from app.services.ingest.service import IngestionService
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.models import ModelRegistry
from app.services.scoring.scorer import compute_scores
from app.services.verify.citations import verify_citations
from app.services.verify.claims import AtomicClaim, split_into_claims
from app.services.verify.explanations import build_explanation
from app.services.verify.nli import NLIChecker, NLIScores
from app.services.verify.rules import check_rules
from app.services.verify.self_contradiction import detect_self_contradictions
from app.services.verify.spans import SpanDetector

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "there"}


def _lexical_overlap(claim: str, evidence: str) -> float:
    c_words = {w.lower() for w in _WORD_RE.findall(claim)} - _STOPWORDS
    e_words = {w.lower() for w in _WORD_RE.findall(evidence)} - _STOPWORDS
    if not c_words:
        return 0.0
    return len(c_words & e_words) / len(c_words)


class VerificationService:
    """Shared verification engine for both P2 (/verify) and P7 (/ask)."""

    def __init__(
        self,
        registry: ModelRegistry,
        ingestion_service: IngestionService,
        db_path: Path | None = None,
    ) -> None:
        self.registry = registry
        self.ingestion_service = ingestion_service
        self.retriever = HybridRetriever(registry)
        self.nli = NLIChecker(registry)
        self.span_detector = SpanDetector(registry)
        self.db_path = db_path

    def verify(
        self,
        request: VerifyRequest,
        *,
        enable_nli: bool = True,
        enable_rules: bool = True,
        enable_spans: bool = True,
        enable_citations: bool = True,
        enable_self_contradiction: bool = True,
        persist: bool = True,
    ) -> VerifyResponse:
        start = time.perf_counter()
        deadline = start + thresholds.retrieval.max_verify_seconds
        report_id = str(uuid.uuid4())
        unfinished_checks: list[str] = []

        atomic_claims = split_into_claims(request.response_text)
        corpus_chunks = self._get_candidate_chunks(request)
        corpus_index = self.retriever.build_index(corpus_chunks) if corpus_chunks else None

        checkable_indices = [
            i for i, c in enumerate(atomic_claims) if c.claim_type in ("factual", "inference")
        ]

        # Retrieve top-3 evidence chunks per checkable claim (with time & NLI pair budget)
        claim_evidence: dict[int, list[dict[str, Any]]] = {}
        nli_pairs: list[tuple[str, str]] = []
        pair_map: list[tuple[int, int]] = []  # (claim_idx, ev_idx)
        per_claim_nli = 1 if len(checkable_indices) > 8 else thresholds.retrieval.top_k_rerank

        for c_idx in checkable_indices:
            if time.perf_counter() >= deadline:
                if "retrieval" not in unfinished_checks:
                    unfinished_checks.append("retrieval")
                break
            claim = atomic_claims[c_idx]
            ev_list = self.retriever.search_chunks(
                claim.text,
                corpus_chunks,
                top_k=thresholds.retrieval.top_k_rerank,
                corpus_index=corpus_index,
            )
            claim_evidence[c_idx] = ev_list
            if enable_nli:
                for e_idx, ev in enumerate(ev_list[:per_claim_nli]):
                    if len(nli_pairs) >= thresholds.retrieval.max_nli_pairs:
                        break
                    nli_pairs.append((ev["text"], claim.text))
                    pair_map.append((c_idx, e_idx))

        # Mini-batched NLI inference respecting the wall-clock deadline
        nli_results: list[NLIScores] = []
        if enable_nli and nli_pairs:
            for b_start in range(0, len(nli_pairs), 2):
                if time.perf_counter() >= deadline - 0.5:
                    if "nli" not in unfinished_checks:
                        unfinished_checks.append("nli")
                    break
                nli_results.extend(self.nli.predict_batch(nli_pairs[b_start : b_start + 2]))
        nli_by_claim: dict[int, list[NLIScores]] = {c_idx: [] for c_idx in checkable_indices}
        for (c_idx, _), score in zip(pair_map[: len(nli_results)], nli_results):
            nli_by_claim[c_idx].append(score)

        # Self-contradiction check across claims within the response (only if budget remains)
        if enable_self_contradiction and time.perf_counter() < deadline:
            self_contradictions = detect_self_contradictions(atomic_claims, self.nli, use_nli=enable_nli)
        else:
            self_contradictions = []
            if enable_self_contradiction and len(checkable_indices) >= 2:
                unfinished_checks.append("self_contradiction")
        self_contra_by_id = {sc.claim_b_id: sc for sc in self_contradictions}

        claim_results: list[ClaimResult] = []
        flagged_spans: list[FlaggedSpan] = []
        max_contradiction_prob = 0.0
        min_entail_prob = 1.0
        rule_failures = 0
        citation_failures = 0
        top_retrieval_scores: list[float] = []
        trust_scores: list[float] = []
        all_top_evidence_texts: list[str] = []

        for idx, claim in enumerate(atomic_claims):
            if claim.claim_type not in ("factual", "inference"):
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="UNVERIFIABLE",
                        explanation=f"Skipped verification because claim is classified as {claim.claim_type}.",
                    )
                )
                continue

            ev_list = claim_evidence.get(idx, [])
            sc_hit = self_contra_by_id.get(claim.claim_id)
            if sc_hit is not None:
                reason = build_explanation("self_contradiction", claim.text, sc_hit.claim_a_text, sc_hit.reason)
                flagged_spans.append(
                    FlaggedSpan(
                        text=claim.text,
                        reason=reason,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        check="self_contradiction",
                    )
                )
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="CONTRADICTED",
                        evidence=ev_list,
                        source=ev_list[0].get("source_name") if ev_list else None,
                        explanation=reason,
                    )
                )
                max_contradiction_prob = max(max_contradiction_prob, 0.9)
                continue

            if enable_citations:
                cit_findings = verify_citations(claim.text, corpus_chunks)
                bad_cits = [cf for cf in cit_findings if cf.status in ("not_found", "fabricated")]
                if bad_cits:
                    citation_failures += 1
                    cf = bad_cits[0]
                    check_name = f"citation_{cf.status}"
                    reason = build_explanation(check_name, claim.text, None, cf.reason) if cf.status == "not_found" else cf.reason
                    if cf.status == "not_found":
                        reason = f"[{check_name}] {cf.reason}"
                    flagged_spans.append(
                        FlaggedSpan(
                            text=claim.text,
                            reason=reason,
                            start_char=claim.start_char,
                            end_char=claim.end_char,
                            check=check_name,
                        )
                    )
                    claim_results.append(
                        ClaimResult(
                            claim_id=claim.claim_id,
                            text=claim.text,
                            start_char=claim.start_char,
                            end_char=claim.end_char,
                            claim_type=claim.claim_type,
                            status="CONTRADICTED" if cf.status == "fabricated" else "UNSUPPORTED",
                            evidence=ev_list,
                            source=ev_list[0].get("source_name") if ev_list else None,
                            explanation=reason,
                        )
                    )
                    continue

            if not ev_list:
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="UNVERIFIABLE",
                        explanation=build_explanation("no_evidence", claim.text),
                    )
                )
                continue

            best_ev = ev_list[0]
            all_top_evidence_texts.append(best_ev["text"])
            best_ret_score = float(best_ev.get("retrieval_score", 0.0))
            top_retrieval_scores.append(best_ret_score)

            tier = best_ev.get("trust_tier", "standard")
            trust_scores.append(thresholds.scoring.trust_tiers.get(tier, 0.75))

            overlap = _lexical_overlap(claim.text, best_ev["text"])
            if best_ret_score < thresholds.retrieval.min_evidence_score and overlap < 0.25:
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="UNVERIFIABLE",
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                        explanation=build_explanation("no_evidence", claim.text),
                    )
                )
                continue

            # Run deterministic rules against combined top evidence & best evidence
            combined_ev_text = " ".join(e["text"] for e in ev_list)
            if enable_rules:
                rule_res = check_rules(claim.text, best_ev["text"])
                if rule_res.passed and len(ev_list) > 1:
                    rule_res = check_rules(claim.text, combined_ev_text)
            else:
                from app.services.verify.rules import RuleCheckResult
                rule_res = RuleCheckResult(passed=True)

            nli_list = nli_by_claim.get(idx, [])
            best_entail = max((s.entailment for s in nli_list), default=0.0)
            best_contra = max((s.contradiction for s in nli_list), default=0.0)
            max_contradiction_prob = max(max_contradiction_prob, best_contra)
            if nli_list:
                min_entail_prob = min(min_entail_prob, best_entail)

            nli_loaded = enable_nli and (self.registry.nli_model is not None)

            # Disable heuristic negation rule when NLI is loaded (ablation showed it hurts dev F1)
            if nli_loaded and rule_res.check_name == "rule_negation_mismatch":
                from app.services.verify.rules import RuleCheckResult
                rule_res = RuleCheckResult(passed=True)

            if rule_res.contradicted or (best_contra >= thresholds.nli.contradiction_threshold and best_contra > best_entail):
                if not rule_res.passed:
                    rule_failures += 1
                    check_name = rule_res.check_name or "rule_contradiction"
                    detail = rule_res.reason
                else:
                    check_name = "nli_contradiction"
                    detail = f"NLI contradiction probability {best_contra:.2f}."
                reason = build_explanation(check_name, claim.text, best_ev["text"], detail)
                status = "CONTRADICTED"
                flagged_spans.append(
                    FlaggedSpan(
                        text=claim.text,
                        reason=reason,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        check=check_name,
                    )
                )
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status=status,
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                        explanation=reason,
                        suggested_correction=rule_res.suggested_correction,
                    )
                )
            elif not rule_res.passed:
                rule_failures += 1
                check_name = rule_res.check_name or "rule_check"
                reason = build_explanation(check_name, claim.text, best_ev["text"], rule_res.reason)
                flagged_spans.append(
                    FlaggedSpan(
                        text=claim.text,
                        reason=reason,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        check=check_name,
                    )
                )
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="UNSUPPORTED",
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                        explanation=reason,
                        suggested_correction=rule_res.suggested_correction,
                    )
                )
            elif (nli_loaded and best_entail >= thresholds.nli.entailment_threshold) or (
                not nli_loaded and overlap >= 0.5
            ):
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="SUPPORTED",
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                    )
                )
            elif nli_loaded:
                # NLI 'neutral' must not flag a claim by itself
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="SUPPORTED",
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                    )
                )
            else:
                check_name = "insufficient_evidence"
                reason = build_explanation(
                    check_name,
                    claim.text,
                    best_ev["text"],
                    "Evidence does not entail the claim.",
                )
                flagged_spans.append(
                    FlaggedSpan(
                        text=claim.text,
                        reason=reason,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        check=check_name,
                    )
                )
                claim_results.append(
                    ClaimResult(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        start_char=claim.start_char,
                        end_char=claim.end_char,
                        claim_type=claim.claim_type,
                        status="UNSUPPORTED",
                        evidence=ev_list,
                        source=best_ev.get("source_name"),
                        explanation=reason,
                    )
                )

        # Token-level span detector (LettuceDetect) with wall-clock deadline guard
        span_coverage = 0.0
        detected_spans: list = []
        if enable_spans and (all_top_evidence_texts or request.source_context):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.1 and self.registry.span_detector is not None:
                unfinished_checks.append("span_detector")
            else:
                combined_ctx = (
                    "\n".join(request.source_context)
                    if request.source_context
                    else "\n".join(dict.fromkeys(all_top_evidence_texts))
                )
                if self.registry.span_detector is not None:
                    pool = ThreadPoolExecutor(max_workers=1)
                    fut = pool.submit(self.span_detector.detect, combined_ctx, request.response_text)
                    try:
                        detected_spans = fut.result(timeout=max(0.1, remaining))
                    except FuturesTimeoutError:
                        unfinished_checks.append("span_detector")
                        detected_spans = []
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                if detected_spans:
                    flagged_chars = sum(s.end_char - s.start_char for s in detected_spans)
                    span_coverage = min(1.0, flagged_chars / max(1, len(request.response_text)))
                    existing_texts = {fs.text for fs in flagged_spans}
                    for ds in detected_spans:
                        if ds.text not in existing_texts:
                            flagged_spans.append(
                                FlaggedSpan(
                                    text=ds.text,
                                    reason=build_explanation("span_detector", ds.text, combined_ctx, f"Unsupported span confidence {ds.score:.2f}."),
                                    start_char=ds.start_char,
                                    end_char=ds.end_char,
                                    check="span_detector",
                                )
                            )

        n_checked = len(checkable_indices)
        rule_failure_rate = (rule_failures / n_checked) if n_checked > 0 else 0.0
        citation_failure_rate = (citation_failures / n_checked) if n_checked > 0 else 0.0
        retrieval_quality: Optional[float] = (
            sum(top_retrieval_scores) / len(top_retrieval_scores)
            if top_retrieval_scores
            else None
        )
        source_credibility: Optional[float] = (
            sum(trust_scores) / len(trust_scores) if trust_scores else None
        )

        scored = compute_scores(
            claims=claim_results,
            max_contradiction_prob=max_contradiction_prob,
            span_coverage=span_coverage,
            rule_failure_rate=rule_failure_rate,
            citation_failure_rate=citation_failure_rate,
            retrieval_quality=retrieval_quality,
            source_credibility=source_credibility,
            calibrated_model=self.registry.calibrator,
        )

        # Best dev-ablation system (A: LettuceDetect) drives verdict when loaded;
        # other checks remain in claims[]/flagged_spans[] as warnings/explanations.
        verdict = scored.verdict
        recommendation = scored.recommendation
        reliability_score = scored.reliability_score
        hallucination_probability = scored.hallucination_probability

        if enable_spans and self.registry.span_detector is not None and scored.verifiability != "unverifiable":
            has_fabricated_cit = any(fs.check == "citation_fabricated" for fs in flagged_spans)

            # Two-check agreement on the same claim, OR single contradiction on short claim + source_context
            is_short_supplied = request.source_context is not None and len(checkable_indices) <= 2
            confirmed_contradiction = False
            for c in claim_results:
                if c.claim_type not in ("factual", "inference"):
                    continue
                c_checks = {
                    fs.check
                    for fs in flagged_spans
                    if fs.start_char is not None
                    and fs.end_char is not None
                    and not (fs.end_char <= c.start_char or fs.start_char >= c.end_char)
                }
                has_num = "rule_number_mismatch" in c_checks
                has_nli = "nli_contradiction" in c_checks
                has_span_c = any(
                    not (ds.end_char <= c.start_char or ds.start_char >= c.end_char)
                    for ds in detected_spans
                )
                if (has_num and has_nli) or ((has_num or has_nli) and has_span_c):
                    confirmed_contradiction = True
                    break
                if is_short_supplied and len(c.text) <= 120 and (has_num or has_nli):
                    confirmed_contradiction = True
                    break

            if unfinished_checks:
                verdict = "partially_reliable" if len(detected_spans) == 0 else "misleading"
                recommendation = "HUMAN_REVIEW"
                reliability_score = min(reliability_score, 0.50)
                hallucination_probability = round(1.0 - reliability_score, 4)
            elif len(detected_spans) == 0 and not has_fabricated_cit and not confirmed_contradiction:
                verdict = "trustworthy"
                recommendation = "ACCEPT"
                reliability_score = max(reliability_score, 0.80)
                hallucination_probability = round(1.0 - reliability_score, 4)
            elif len(detected_spans) == 0 and not has_fabricated_cit and confirmed_contradiction:
                verdict = "misleading"
                recommendation = "HUMAN_REVIEW"
                reliability_score = min(reliability_score, 0.35)
                hallucination_probability = round(1.0 - reliability_score, 4)
            else:
                verdict = "fabricated" if has_fabricated_cit else "misleading"
                recommendation = "REJECT"
                reliability_score = min(reliability_score, 0.35)
                hallucination_probability = round(1.0 - reliability_score, 4)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response = VerifyResponse(
            reliability_score=reliability_score,
            hallucination_probability=hallucination_probability,
            verdict=verdict,
            flagged_spans=flagged_spans,
            confidence=scored.confidence,
            factual_consistency=scored.factual_consistency,
            semantic_correctness=scored.semantic_correctness,
            source_credibility=scored.source_credibility,
            claims=claim_results,
            recommendation=recommendation,
            verifiability=scored.verifiability,
            calibrated=scored.calibrated,
            unfinished_checks=unfinished_checks,
            latency_ms=latency_ms,
            report_id=report_id,
        )

        if persist:
            self._persist_report(request.workspace_id, response)
        logger.info(
            "verify_completed",
            report_id=report_id,
            workspace_id=request.workspace_id,
            verdict=response.verdict,
            recommendation=response.recommendation,
            flagged_count=len(flagged_spans),
            latency_ms=latency_ms,
        )
        return response

    def _get_candidate_chunks(self, request: VerifyRequest) -> list[dict[str, Any]]:
        if request.source_context:
            chunks: list[dict[str, Any]] = []
            for idx, ctx in enumerate(request.source_context, start=1):
                if not ctx or not ctx.strip():
                    continue
                for c in chunk_text_by_tokens(
                    text=ctx.strip(),
                    source=f"source_context_{idx}",
                    file_type="CONTEXT",
                    target_tokens=thresholds.retrieval.chunk_target_tokens,
                    overlap_tokens=thresholds.retrieval.chunk_overlap_tokens,
                    page=idx,
                ):
                    chunks.append(
                        {
                            "source_name": c.source,
                            "file_type": c.file_type,
                            "chunk_index": c.chunk_index,
                            "page": c.page,
                            "row_num": c.row,
                            "char_start": c.char_start,
                            "char_end": c.char_end,
                            "text": c.text,
                            "trust_tier": "standard",
                        }
                    )
            return chunks
        return self.ingestion_service.get_workspace_chunks(request.workspace_id)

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
            if response.recommendation != "ACCEPT":
                conn.execute(
                    """
                    INSERT INTO reviews (id, report_id, status, created_at, updated_at)
                    VALUES (?, ?, 'pending', ?, ?)
                    """,
                    (str(uuid.uuid4()), response.report_id, now, now),
                )
