from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ClaimType = Literal["factual", "assumption", "opinion", "inference"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?!\[\d+\])|\n+")

_OPINION_PATTERNS = re.compile(
    r"\b(i think|in my opinion|we believe|i believe|arguably|best|worst|should|ought to|prefer|wonderful|terrible)\b",
    re.IGNORECASE,
)
_ASSUMPTION_PATTERNS = re.compile(
    r"\b(assuming|assume|suppose|presumably|hypothetically|let's say|if we assume)\b",
    re.IGNORECASE,
)
_INFERENCE_PATTERNS = re.compile(
    r"\b(therefore|thus|hence|consequently|this means|which implies|as a result|it follows that|we can conclude)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AtomicClaim:
    claim_id: str
    text: str
    start_char: int
    end_char: int
    claim_type: ClaimType


def classify_claim(text: str) -> ClaimType:
    """Classify a claim as factual, assumption, opinion, or inference."""
    if _OPINION_PATTERNS.search(text):
        return "opinion"
    if _ASSUMPTION_PATTERNS.search(text):
        return "assumption"
    if _INFERENCE_PATTERNS.search(text):
        return "inference"
    return "factual"


def split_into_claims(response_text: str) -> list[AtomicClaim]:
    """Split response_text into atomic claims with exact character offsets."""
    if not response_text or not response_text.strip():
        return []

    claims: list[AtomicClaim] = []
    cursor = 0
    idx = 0

    for raw_part in _SENTENCE_SPLIT_RE.split(response_text):
        part = raw_part.strip()
        if not part:
            continue
        start = response_text.find(part, cursor)
        if start == -1:
            start = response_text.find(part)
        end = start + len(part)
        cursor = end

        # Further split compound sentences on '; ' when both sides are substantial
        if "; " in part:
            sub_cursor = start
            for sub in part.split("; "):
                sub_clean = sub.strip()
                if len(sub_clean) < 8:
                    continue
                s_start = response_text.find(sub_clean, sub_cursor)
                if s_start == -1:
                    s_start = sub_cursor
                s_end = s_start + len(sub_clean)
                sub_cursor = s_end
                idx += 1
                claims.append(
                    AtomicClaim(
                        claim_id=f"c{idx}",
                        text=sub_clean,
                        start_char=s_start,
                        end_char=s_end,
                        claim_type=classify_claim(sub_clean),
                    )
                )
        else:
            idx += 1
            claims.append(
                AtomicClaim(
                    claim_id=f"c{idx}",
                    text=part,
                    start_char=start,
                    end_char=end,
                    claim_type=classify_claim(part),
                )
            )

    return claims
