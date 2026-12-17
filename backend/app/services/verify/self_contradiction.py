from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.thresholds import thresholds
from app.services.verify.claims import AtomicClaim
from app.services.verify.nli import NLIChecker
from app.services.verify.rules import check_rules

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "there"}


@dataclass(frozen=True)
class SelfContradiction:
    claim_a_id: str
    claim_b_id: str
    claim_a_text: str
    claim_b_text: str
    reason: str


def _shares_topic(a: str, b: str) -> bool:
    wa = {w.lower() for w in _WORD_RE.findall(a)} - _STOPWORDS
    wb = {w.lower() for w in _WORD_RE.findall(b)} - _STOPWORDS
    return len(wa & wb) >= 2


def detect_self_contradictions(
    claims: list[AtomicClaim],
    nli: NLIChecker,
    use_nli: bool = True,
) -> list[SelfContradiction]:
    """Compare related checkable claims within the same response for internal contradictions."""
    checkable = [c for c in claims if c.claim_type in ("factual", "inference")]
    if len(checkable) < 2:
        return []

    contradictions: list[SelfContradiction] = []
    nli_candidates: list[tuple[AtomicClaim, AtomicClaim]] = []

    for i in range(len(checkable)):
        for j in range(i + 1, len(checkable)):
            ca, cb = checkable[i], checkable[j]
            if not _shares_topic(ca.text, cb.text):
                continue
            rule_res = check_rules(cb.text, ca.text)
            if rule_res.contradicted:
                contradictions.append(
                    SelfContradiction(
                        claim_a_id=ca.claim_id,
                        claim_b_id=cb.claim_id,
                        claim_a_text=ca.text,
                        claim_b_text=cb.text,
                        reason=f"Internal contradiction between claims: {rule_res.reason}",
                    )
                )
            elif use_nli:
                nli_candidates.append((ca, cb))

    if nli_candidates and nli.registry.nli_model is not None:
        pairs = [(ca.text, cb.text) for ca, cb in nli_candidates]
        scores = nli.predict_batch(pairs)
        for (ca, cb), sc in zip(nli_candidates, scores):
            if sc.contradiction >= thresholds.nli.contradiction_threshold:
                contradictions.append(
                    SelfContradiction(
                        claim_a_id=ca.claim_id,
                        claim_b_id=cb.claim_id,
                        claim_a_text=ca.text,
                        claim_b_text=cb.text,
                        reason=f"NLI internal contradiction (prob={sc.contradiction:.2f}) with earlier claim.",
                    )
                )

    return contradictions
