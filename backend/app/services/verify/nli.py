from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from app.services.retrieval.models import ModelRegistry


@dataclass(frozen=True)
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float


class NLIChecker:
    """Batched NLI inference using cross-encoder/nli-deberta-v3-base."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def predict_batch(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScores]:
        """Run NLI on (premise=evidence, hypothesis=claim) pairs."""
        if not pairs:
            return []
        if self.registry.nli_model is None or self.registry.nli_tokenizer is None:
            return [NLIScores(entailment=0.0, contradiction=0.0, neutral=1.0) for _ in pairs]

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]

        encoded = self.registry.nli_tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.registry.nli_model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        id2label = self.registry.nli_id2label
        results: list[NLIScores] = []
        for row in probs:
            scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
            for idx, val in enumerate(row):
                lbl = id2label.get(idx, "").lower()
                if "entail" in lbl:
                    scores["entailment"] = float(val)
                elif "contradict" in lbl:
                    scores["contradiction"] = float(val)
                elif "neutral" in lbl:
                    scores["neutral"] = float(val)
            results.append(
                NLIScores(
                    entailment=scores["entailment"],
                    contradiction=scores["contradiction"],
                    neutral=scores["neutral"],
                )
            )
        return results
