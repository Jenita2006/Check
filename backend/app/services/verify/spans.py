from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.services.retrieval.models import ModelRegistry


@dataclass(frozen=True)
class DetectedSpan:
    text: str
    start_char: int
    end_char: int
    score: float


class SpanDetector:
    """Token-level unsupported span detector using official LettuceDetect."""

    def __init__(self, registry: ModelRegistry, min_confidence: float = 0.0) -> None:
        self.registry = registry
        self.min_confidence = min_confidence

    def detect(
        self,
        context: str,
        answer: str,
        question: Optional[str] = None,
    ) -> list[DetectedSpan]:
        """Return character spans in `answer` predicted as unsupported by LettuceDetect."""
        if self.registry.span_detector is None or not context.strip() or not answer.strip():
            return []

        raw_spans = self.registry.span_detector.predict(
            context=[context],
            answer=answer,
            question=question,
            output_format="spans",
            min_confidence=self.min_confidence,
        )
        spans: list[DetectedSpan] = []
        for s in raw_spans:
            snippet = str(s.get("text", "")).strip()
            if not snippet:
                continue
            spans.append(
                DetectedSpan(
                    text=snippet,
                    start_char=int(s.get("start", 0)),
                    end_char=int(s.get("end", 0)),
                    score=round(float(s.get("confidence", 0.0)), 4),
                )
            )
        return spans
