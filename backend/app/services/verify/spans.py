from __future__ import annotations

from dataclasses import dataclass

import torch

from app.services.retrieval.models import ModelRegistry


@dataclass(frozen=True)
class DetectedSpan:
    text: str
    start_char: int
    end_char: int
    score: float


class SpanDetector:
    """Token-level unsupported span detector using ModernBERT (LettuceDetect)."""

    def __init__(self, registry: ModelRegistry, threshold: float = 0.80) -> None:
        self.registry = registry
        self.threshold = threshold

    def detect(self, context: str, answer: str) -> list[DetectedSpan]:
        """Return contiguous character spans in `answer` predicted as unsupported."""
        if (
            self.registry.span_detector is None
            or self.registry.span_tokenizer is None
            or not context.strip()
            or not answer.strip()
        ):
            return []

        encoded = self.registry.span_tokenizer(
            context,
            answer,
            truncation=True,
            max_length=1024,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        sequence_ids = encoded.sequence_ids(0)

        with torch.no_grad():
            logits = self.registry.span_detector(**encoded).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        # Find which label index corresponds to hallucinated/unsupported (usually 1)
        hal_idx = 1
        for idx, lbl in self.registry.span_id2label.items():
            if "hal" in lbl or "unsup" in lbl or "1" in lbl:
                hal_idx = idx
                break

        flagged_ranges: list[tuple[int, int, float]] = []
        for pos, seq_id in enumerate(sequence_ids):
            if seq_id != 1:  # Only inspect tokens belonging to `answer`
                continue
            start_c, end_c = offset_mapping[pos]
            if end_c <= start_c:
                continue
            p_hal = float(probs[pos][hal_idx])
            if p_hal >= self.threshold:
                if flagged_ranges and start_c <= flagged_ranges[-1][1] + 1:
                    prev_s, prev_e, prev_p = flagged_ranges[-1]
                    flagged_ranges[-1] = (prev_s, max(prev_e, end_c), max(prev_p, p_hal))
                else:
                    flagged_ranges.append((start_c, end_c, p_hal))

        spans: list[DetectedSpan] = []
        for s_c, e_c, sc in flagged_ranges:
            snippet = answer[s_c:e_c].strip()
            if len(snippet) >= 3:
                spans.append(DetectedSpan(text=snippet, start_char=s_c, end_char=e_c, score=round(sc, 4)))
        return spans
