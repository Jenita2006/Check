"""Dataset loaders for SatyaCheck evaluation and training.

Supports:
- RAGTruth JSONL format
- Organiser benchmark datasets (drop JSON/JSONL into ml/data/organiser/)
- Small hand-written sanity cases (never reported as benchmark results)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class EvalExample:
    example_id: str
    doc_id: str
    response_text: str
    source_context: list[str]
    is_hallucinated: bool  # True = hallucinated/unreliable, False = faithful
    dataset_source: str


def load_jsonl(path: Path, dataset_source: str) -> list[EvalExample]:
    if not path.exists():
        return []
    examples: list[EvalExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ctx = row.get("source_context") or row.get("context") or []
            if isinstance(ctx, str):
                ctx = [ctx]
            label = row.get("is_hallucinated")
            if label is None:
                labels = row.get("labels", [])
                label = bool(labels)
            examples.append(
                EvalExample(
                    example_id=str(row.get("id", f"{dataset_source}_{idx}")),
                    doc_id=str(row.get("doc_id", row.get("source_id", f"doc_{idx}"))),
                    response_text=str(row["response_text"]),
                    source_context=[str(c) for c in ctx],
                    is_hallucinated=bool(label),
                    dataset_source=dataset_source,
                )
            )
    return examples


def load_handwritten_sanity_cases() -> list[EvalExample]:
    """Small hand-written sanity cases for offline unit/ablation checks (NOT a benchmark)."""
    return [
        EvalExample(
            example_id="hw_1",
            doc_id="doc_students",
            response_text="There are 3 students.",
            source_context=["Semester 3. Total students: 60."],
            is_hallucinated=True,
            dataset_source="handwritten_sanity",
        ),
        EvalExample(
            example_id="hw_2",
            doc_id="doc_students",
            response_text="There are 60 students in Semester 3.",
            source_context=["Semester 3. Total students: 60."],
            is_hallucinated=False,
            dataset_source="handwritten_sanity",
        ),
        EvalExample(
            example_id="hw_3",
            doc_id="doc_uni",
            response_text="The university was not founded in 1995.",
            source_context=["The university was founded in 1995 in Chennai."],
            is_hallucinated=True,
            dataset_source="handwritten_sanity",
        ),
        EvalExample(
            example_id="hw_4",
            doc_id="doc_self",
            response_text="The lab has 20 computers. Actually, the lab has 12 computers.",
            source_context=["The lab has 20 computers."],
            is_hallucinated=True,
            dataset_source="handwritten_sanity",
        ),
        EvalExample(
            example_id="hw_5",
            doc_id="doc_cit",
            response_text="Quantum computing uses qubits according to (Smith, 2024).",
            source_context=["Smith (2024) discusses classical sorting algorithms and arrays."],
            is_hallucinated=True,
            dataset_source="handwritten_sanity",
        ),
        EvalExample(
            example_id="hw_6",
            doc_id="doc_py",
            response_text="The backend uses Python 3.11 and FastAPI.",
            source_context=["SatyaCheck backend is built with Python 3.11 and FastAPI."],
            is_hallucinated=False,
            dataset_source="handwritten_sanity",
        ),
    ]
