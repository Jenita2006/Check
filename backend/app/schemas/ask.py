from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from app.schemas.verify import VerifyResponse


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    workspace_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    stream: bool = False

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool = False
    mode: Literal["documents", "sql", "abstained"] = "documents"
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    sql_query: Optional[str] = None
    sql_rows: Optional[list[dict[str, Any]]] = None
    verification: VerifyResponse
