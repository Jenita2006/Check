from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_AUTHOR_YEAR_RE = re.compile(r"\(([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?),?\s*((?:19|20)\d{2})\)")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "according", "states", "shows", "reports", "paper", "study", "et", "al",
}


@dataclass(frozen=True)
class CitationFinding:
    citation: str
    status: Literal["valid", "not_found", "fabricated"]
    reason: str


def extract_citations(text: str) -> list[str]:
    """Extract URLs, DOIs, and (Author, Year) citations from text."""
    found: list[str] = []
    for m in _URL_RE.finditer(text):
        found.append(m.group(0).rstrip(".,;"))
    for m in _DOI_RE.finditer(text):
        found.append(m.group(0).rstrip(".,;"))
    for m in _AUTHOR_YEAR_RE.finditer(text):
        found.append(f"{m.group(1)} ({m.group(2)})")
    # Deduplicate preserving order
    return list(dict.fromkeys(found))


def verify_citations(
    claim_text: str,
    corpus_chunks: list[dict[str, Any]],
) -> list[CitationFinding]:
    """Verify citations in claim_text against the local source registry/chunks.

    Offline policy:
    - Report 'not_found' ('not found in trusted sources') if citation is absent.
    - Report 'fabricated' ONLY with positive proof: the cited source exists in the
      local registry, was inspected, and does not contain the claim's subject.
    """
    citations = extract_citations(claim_text)
    if not citations:
        return []

    findings: list[CitationFinding] = []
    claim_keywords = {
        w.lower() for w in _WORD_RE.findall(claim_text) if len(w) > 3
    } - _STOPWORDS

    for cit in citations:
        cit_lower = cit.lower()
        # Look for chunks whose source_name or text mentions the citation
        matching_chunks = [
            c
            for c in corpus_chunks
            if cit_lower in c.get("source_name", "").lower()
            or cit_lower in c.get("text", "").lower()
            or (
                "(" in cit_lower
                and cit_lower.split(" (")[0].split()[0] in c.get("text", "").lower()
                and cit_lower.split("(")[1].rstrip(")") in c.get("text", "").lower()
            )
        ]

        if not matching_chunks:
            findings.append(
                CitationFinding(
                    citation=cit,
                    status="not_found",
                    reason=f"Citation '{cit}' was not found in trusted sources.",
                )
            )
            continue

        # Positive proof check: cited source exists, check if claim subject appears in it
        cit_tokens = {w.lower() for w in _WORD_RE.findall(cit)}
        subject_keywords = claim_keywords - cit_tokens
        source_text = " ".join(c.get("text", "").lower() for c in matching_chunks)
        overlap = [kw for kw in subject_keywords if kw in source_text]
        if subject_keywords and len(overlap) == 0:
            src_name = matching_chunks[0].get("source_name", cit)
            findings.append(
                CitationFinding(
                    citation=cit,
                    status="fabricated",
                    reason=(
                        f"Cited source '{src_name}' exists in local sources but does not "
                        f"contain the claim's subject ({', '.join(sorted(subject_keywords)[:4])})."
                    ),
                )
            )
        else:
            findings.append(
                CitationFinding(
                    citation=cit,
                    status="valid",
                    reason=f"Citation '{cit}' matched in local trusted sources.",
                )
            )

    return findings
