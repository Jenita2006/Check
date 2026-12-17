from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NEGATION_RE = re.compile(
    r"\b(not|never|no|none|neither|nor|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|without)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "there",
    "here", "this", "that", "these", "those", "and", "or", "total", "number",
}


@dataclass(frozen=True)
class RuleCheckResult:
    passed: bool
    check_name: Optional[str] = None
    reason: Optional[str] = None
    suggested_correction: Optional[str] = None
    contradicted: bool = False


def _normalize_num(num_str: str) -> str:
    return num_str.replace(",", "")


def _extract_number_bindings(text: str) -> list[tuple[str, set[str]]]:
    """Bind each number in text to nearby content nouns/units within the same sentence/clause."""
    # Ignore inline bracketed citation markers like [1], [2]
    cleaned = re.sub(r"\[\d+\]", "", text)
    bindings: list[tuple[str, set[str]]] = []
    clauses = re.split(r"[.!?\n;]+", cleaned)

    for clause in clauses:
        tokens = list(re.finditer(r"\b[a-zA-Z0-9.,]+\b", clause))
        for i, m in enumerate(tokens):
            tok = m.group(0).rstrip(".,")
            if not _NUMBER_RE.fullmatch(tok):
                continue
            norm_num = _normalize_num(tok)
            context_words: set[str] = set()
            for j in range(max(0, i - 2), min(len(tokens), i + 3)):
                if j == i:
                    continue
                w = tokens[j].group(0).lower().strip(".,:;!?")
                if w.isalpha() and w not in _STOPWORDS and len(w) > 1:
                    context_words.add(w)
            bindings.append((norm_num, context_words))
    return bindings


def check_rules(claim_text: str, evidence_text: str) -> RuleCheckResult:
    """Run deterministic rule checks: number-entity binding, dates/years, negation."""
    if not evidence_text.strip():
        return RuleCheckResult(passed=True)

    # 1. Number-entity-unit binding check
    claim_bindings = _extract_number_bindings(claim_text)
    ev_bindings = _extract_number_bindings(evidence_text)

    if claim_bindings and ev_bindings:
        for c_num, c_ctx in claim_bindings:
            # Find evidence numbers sharing at least one entity/unit word
            best_overlap = 0
            matched_ev_nums: list[str] = []
            for e_num, e_ctx in ev_bindings:
                overlap = len(c_ctx & e_ctx)
                if overlap > 0:
                    if overlap > best_overlap:
                        best_overlap = overlap
                        matched_ev_nums = [e_num]
                    elif overlap == best_overlap:
                        matched_ev_nums.append(e_num)

            if matched_ev_nums and c_num not in matched_ev_nums:
                right_val = matched_ev_nums[0]
                shared_terms = ", ".join(sorted(c_ctx & {w for e_n, e_c in ev_bindings if e_n == right_val for w in e_c}))
                return RuleCheckResult(
                    passed=False,
                    contradicted=True,
                    check_name="rule_number_mismatch",
                    reason=(
                        f"Numeric mismatch on '{shared_terms or 'value'}': "
                        f"claim states '{c_num}', but evidence states '{right_val}'."
                    ),
                    suggested_correction=right_val,
                )

            # Also flag if claim number does not appear anywhere in evidence
            all_ev_nums = {e_num for e_num, _ in ev_bindings}
            if c_num not in all_ev_nums:
                return RuleCheckResult(
                    passed=False,
                    contradicted=False,
                    check_name="rule_unverified_number",
                    reason=f"Number '{c_num}' in the claim is not present in the evidence.",
                    suggested_correction=None,
                )

    elif claim_bindings and not ev_bindings:
        c_num = claim_bindings[0][0]
        return RuleCheckResult(
            passed=False,
            contradicted=False,
            check_name="rule_unverified_number",
            reason=f"Number '{c_num}' in the claim has no numeric support in the evidence.",
            suggested_correction=None,
        )

    # 2. Year / date check
    claim_years = set(_YEAR_RE.findall(claim_text))
    ev_years = set(_YEAR_RE.findall(evidence_text))
    if claim_years and ev_years and not claim_years.issubset(ev_years):
        diff = sorted(claim_years - ev_years)
        ev_sorted = sorted(ev_years)
        return RuleCheckResult(
            passed=False,
            contradicted=True,
            check_name="rule_date_mismatch",
            reason=f"Year '{diff[0]}' in claim conflicts with evidence year(s) {', '.join(ev_sorted)}.",
            suggested_correction=ev_sorted[0] if len(ev_sorted) == 1 else None,
        )

    # 3. Negation polarity check against the closest matching sentence in evidence
    claim_neg = bool(_NEGATION_RE.search(claim_text))
    neg_words = {"not", "never", "no", "none", "neither", "nor", "cannot", "without"}
    c_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9]+", claim_text)} - _STOPWORDS - neg_words
    if c_words:
        best_sent = ""
        best_overlap = 0.0
        best_shared = 0
        for sent in re.split(r"[.!?\n]+", evidence_text):
            sent = sent.strip()
            if not sent:
                continue
            s_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9]+", sent)} - _STOPWORDS - neg_words
            shared = len(c_words & s_words)
            ov = shared / len(c_words)
            if ov > best_overlap:
                best_overlap = ov
                best_sent = sent
                best_shared = shared
        if best_sent and best_overlap >= 0.50 and best_shared >= 2:
            ev_neg = bool(_NEGATION_RE.search(best_sent))
            if claim_neg != ev_neg:
                return RuleCheckResult(
                    passed=False,
                    contradicted=True,
                    check_name="rule_negation_mismatch",
                    reason="Claim negation polarity conflicts with the matched evidence sentence.",
                    suggested_correction=None,
                )

    return RuleCheckResult(passed=True)
