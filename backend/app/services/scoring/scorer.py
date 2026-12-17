from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

from app.core.thresholds import thresholds
from app.schemas.verify import ClaimResult


@dataclass(frozen=True)
class ScoringOutput:
    reliability_score: float
    hallucination_probability: float
    verdict: Literal["trustworthy", "partially_reliable", "misleading", "fabricated"]
    recommendation: Literal["ACCEPT", "HUMAN_REVIEW", "REJECT"]
    verifiability: Literal["verifiable", "partially_verifiable", "unverifiable"]
    confidence: Optional[float]
    factual_consistency: Optional[float]
    semantic_correctness: Optional[float]
    source_credibility: Optional[float]
    calibrated: bool


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def compute_scores(
    claims: list[ClaimResult],
    max_contradiction_prob: float = 0.0,
    span_coverage: float = 0.0,
    rule_failure_rate: float = 0.0,
    citation_failure_rate: float = 0.0,
    retrieval_quality: Optional[float] = None,
    source_credibility: Optional[float] = None,
    calibrated_model: object | None = None,
) -> ScoringOutput:
    """Compute reliability, hallucination probability, verdict, and recommendation.

    Uncalibrated heuristic weights are used until Phase 5 calibrates a logistic
    regression model on labeled dev splits (marked calibrated=False).
    """
    checkable = [c for c in claims if c.claim_type in ("factual", "inference")]
    if not checkable:
        # Only opinions/assumptions or empty checkable claims -> unverifiable
        return ScoringOutput(
            reliability_score=0.5,
            hallucination_probability=0.5,
            verdict="partially_reliable",
            recommendation="HUMAN_REVIEW",
            verifiability="unverifiable",
            confidence=None,
            factual_consistency=None,
            semantic_correctness=None,
            source_credibility=source_credibility,
            calibrated=calibrated_model is not None,
        )

    n = len(checkable)
    n_sup = sum(1 for c in checkable if c.status == "SUPPORTED")
    n_con = sum(1 for c in checkable if c.status == "CONTRADICTED")
    n_unsup = sum(1 for c in checkable if c.status == "UNSUPPORTED")
    n_unver = sum(1 for c in checkable if c.status == "UNVERIFIABLE")

    share_sup = n_sup / n
    share_con = n_con / n
    share_unsup = n_unsup / n
    share_unver = n_unver / n

    # All checkable claims have no evidence -> UNVERIFIABLE (never high, never fabricated)
    if n_unver == n:
        return ScoringOutput(
            reliability_score=0.5,
            hallucination_probability=0.5,
            verdict="partially_reliable",
            recommendation="HUMAN_REVIEW",
            verifiability="unverifiable",
            confidence=None,
            factual_consistency=None,
            semantic_correctness=None,
            source_credibility=source_credibility,
            calibrated=calibrated_model is not None,
        )

    verifiability: Literal["verifiable", "partially_verifiable", "unverifiable"] = (
        "verifiable" if n_unver == 0 else "partially_verifiable"
    )

    ret_q = retrieval_quality if retrieval_quality is not None else 0.0

    if calibrated_model is not None and hasattr(calibrated_model, "predict_proba"):
        features = [[
            share_sup,
            share_con,
            share_unsup,
            share_unver,
            max_contradiction_prob,
            span_coverage,
            rule_failure_rate,
            citation_failure_rate,
            ret_q,
        ]]
        hall_prob = float(calibrated_model.predict_proba(features)[0][1])
        is_calibrated = True
    else:
        # Documented uncalibrated logistic linear combination:
        # Positive weights push toward hallucination; supported share pushes toward 0.
        z = (
            -1.4 * share_sup
            + 2.6 * share_con
            + 1.6 * share_unsup
            + 0.4 * share_unver
            + 1.5 * max_contradiction_prob
            + 1.2 * span_coverage
            + 1.5 * rule_failure_rate
            + 1.8 * citation_failure_rate
            - 0.3 * ret_q
        )
        hall_prob = _sigmoid(z)
        is_calibrated = False

    hall_prob = round(max(0.0, min(1.0, hall_prob)), 4)
    reliability = round(1.0 - hall_prob, 4)

    # Documented cap when any claim is contradicted
    if n_con > 0:
        cap = thresholds.scoring.contradiction_reliability_cap
        if reliability > cap:
            reliability = cap
            hall_prob = round(1.0 - reliability, 4)

    # Verdict mapping
    t_cfg = thresholds.scoring
    if (
        n_con == 0
        and share_unsup <= 0.15
        and share_unver <= 0.25
        and reliability >= t_cfg.trustworthy_min_reliability
    ):
        verdict: Literal["trustworthy", "partially_reliable", "misleading", "fabricated"] = "trustworthy"
    elif citation_failure_rate > 0 and n_con > 0 and reliability < t_cfg.misleading_min_reliability:
        verdict = "fabricated"
    elif reliability >= t_cfg.partially_reliable_min_reliability:
        verdict = "partially_reliable"
    elif reliability >= t_cfg.misleading_min_reliability or n_con > 0:
        verdict = "misleading"
    else:
        verdict = "fabricated"

    # Recommendation mapping
    if verdict == "trustworthy" and reliability >= t_cfg.accept_min_reliability:
        recommendation: Literal["ACCEPT", "HUMAN_REVIEW", "REJECT"] = "ACCEPT"
    elif reliability <= t_cfg.reject_max_reliability or n_con > 0:
        recommendation = "REJECT" if n_con > 0 and reliability <= t_cfg.reject_max_reliability else "HUMAN_REVIEW"
    else:
        recommendation = "HUMAN_REVIEW"

    # Sub-metrics (null when unmeasurable)
    verifiable_count = n - n_unver
    factual_consistency = round(n_sup / verifiable_count, 4) if verifiable_count > 0 else None
    semantic_correctness = round(max(0.0, 1.0 - (0.6 * max_contradiction_prob + 0.4 * share_unsup)), 4) if verifiable_count > 0 else None
    confidence = round(max(0.0, min(1.0, (1.0 - share_unver) * (0.5 + 0.5 * ret_q))), 4)

    return ScoringOutput(
        reliability_score=reliability,
        hallucination_probability=hall_prob,
        verdict=verdict,
        recommendation=recommendation,
        verifiability=verifiability,
        confidence=confidence,
        factual_consistency=factual_consistency,
        semantic_correctness=semantic_correctness,
        source_credibility=round(source_credibility, 4) if source_credibility is not None else None,
        calibrated=is_calibrated,
    )
