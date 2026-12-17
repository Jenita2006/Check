from typing import Literal
from pydantic import BaseModel, Field


class SourceRecord(BaseModel):
    id: str
    workspace_id: str
    filename: str
    original_filename: str
    file_type: str
    content_hash: str
    trust_tier: Literal["verified", "standard", "unverified"] = "standard"
    chunk_count: int = 0
    created_at: str


class SourceUploadResponse(BaseModel):
    source: SourceRecord
    deduplicated: bool = False


class SourceListResponse(BaseModel):
    workspace_id: str
    sources: list[SourceRecord] = Field(default_factory=list)
