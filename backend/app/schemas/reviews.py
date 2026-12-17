from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ReviewItem(BaseModel):
    id: str
    report_id: str
    workspace_id: str
    verdict: str
    recommendation: str
    reliability_score: float
    status: Literal["pending", "approved", "edited", "rejected"]
    reviewer_decision: Optional[str] = None
    reviewer_notes: Optional[str] = None
    edited_response: Optional[str] = None
    created_at: str
    updated_at: str


class ReviewListResponse(BaseModel):
    reviews: list[ReviewItem] = Field(default_factory=list)


class ReviewDecisionRequest(BaseModel):
    decision: Literal["approved", "edited", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=2000)
    edited_response: Optional[str] = Field(default=None, max_length=50_000)


class ReportRecord(BaseModel):
    id: str
    workspace_id: str
    endpoint: str
    reliability_score: float
    hallucination_probability: float
    verdict: str
    recommendation: str
    verifiability: str
    payload: dict[str, Any]
    latency_ms: float
    created_at: str
