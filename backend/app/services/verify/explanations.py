from __future__ import annotations


def _snippet(text: str, max_len: int = 140) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def build_explanation(
    check_name: str,
    claim_text: str,
    evidence_text: str | None = None,
    detail: str | None = None,
) -> str:
    """Build a deterministic one-sentence explanation quoting claim and evidence."""
    c_q = _snippet(claim_text, 100)
    if not evidence_text:
        return f"[{check_name}] Claim \"{c_q}\" could not be verified because no matching evidence was found."
    e_q = _snippet(evidence_text, 120)
    if detail:
        return f"[{check_name}] Claim \"{c_q}\" was flagged against evidence \"{e_q}\": {detail}"
    return f"[{check_name}] Claim \"{c_q}\" is not supported by evidence \"{e_q}\"."
