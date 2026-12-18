from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class VerifyRequest(BaseModel):
    response_text: str = Field(..., min_length=1, max_length=50_000)
    source_context: Optional[list[str]] = Field(default=None)
    workspace_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")

    @field_validator("response_text")
    @classmethod
    def response_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("response_text must not be blank")
        return value


class FlaggedSpan(BaseModel):
    text: str
    reason: str
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    check: Optional[str] = None


class ClaimResult(BaseModel):
    claim_id: str
    text: str
    start_char: int
    end_char: int
    claim_type: Literal["factual", "assumption", "opinion", "inference"]
    status: Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "UNVERIFIABLE"]
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    source: Optional[str] = None
    explanation: Optional[str] = None
    suggested_correction: Optional[str] = None


class VerifyResponse(BaseModel):
    reliability_score: float = Field(..., ge=0.0, le=1.0)
    hallucination_probability: float = Field(..., ge=0.0, le=1.0)
    verdict: Literal["trustworthy", "partially_reliable", "misleading", "fabricated"]
    flagged_spans: list[FlaggedSpan] = Field(default_factory=list)

    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    factual_consistency: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    semantic_correctness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source_credibility: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    claims: list[ClaimResult] = Field(default_factory=list)
    recommendation: Literal["ACCEPT", "HUMAN_REVIEW", "REJECT"] = "HUMAN_REVIEW"
    verifiability: Literal["verifiable", "partially_verifiable", "unverifiable"] = "unverifiable"
    calibrated: bool = False
    unfinished_checks: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    report_id: str
