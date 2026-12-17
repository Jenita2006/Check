"""Synthetic perturbation & paraphrase generator for span detector & calibrator training.

Generates labeled examples (number, date, entity, negation, fake citation perturbations)
plus faithful paraphrases to control false positives, with strict document-level splitting
to prevent leakage.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PerturbedSample:
    sample_id: str
    doc_id: str
    context: str
    response: str
    is_hallucinated: bool
    perturbation_type: Literal["faithful", "number", "date", "negation", "entity", "citation"]


SEED_FACTS = [
    ("doc_sem", "Semester 3 has 60 students enrolled in the AI course.", "The AI course in Semester 3 has 60 enrolled students.", "The AI course in Semester 3 has 3 enrolled students.", "number"),
    ("doc_uni", "The university was founded in 1995 in Chennai.", "Founded in 1995, the university is located in Chennai.", "The university was founded in 2005 in Chennai.", "date"),
    ("doc_neg", "The server is offline during scheduled maintenance.", "During scheduled maintenance, the server is offline.", "The server is not offline during scheduled maintenance.", "negation"),
    ("doc_ent", "Dr. Ramanujan led the mathematics department.", "The mathematics department was led by Dr. Ramanujan.", "Dr. Einstein led the mathematics department.", "entity"),
    ("doc_cit", "Smith (2024) reports sorting benchmarks on arrays.", "According to Smith (2024), array sorting benchmarks were reported.", "According to Smith (2024), quantum teleportation was demonstrated.", "citation"),
]


def generate_samples() -> list[PerturbedSample]:
    samples: list[PerturbedSample] = []
    for idx, (doc_id, ctx, faithful, perturbed, p_type) in enumerate(SEED_FACTS, start=1):
        samples.append(
            PerturbedSample(
                sample_id=f"f_{idx}",
                doc_id=doc_id,
                context=ctx,
                response=faithful,
                is_hallucinated=False,
                perturbation_type="faithful",
            )
        )
        samples.append(
            PerturbedSample(
                sample_id=f"p_{idx}",
                doc_id=doc_id,
                context=ctx,
                response=perturbed,
                is_hallucinated=True,
                perturbation_type=p_type,  # type: ignore[arg-type]
            )
        )
    return samples


def split_by_doc_id(
    samples: list[PerturbedSample],
    train_ratio: float = 0.6,
    dev_ratio: float = 0.2,
) -> tuple[list[PerturbedSample], list[PerturbedSample], list[PerturbedSample]]:
    """Deterministic document-level split so no doc_id leaks across train/dev/test."""
    train: list[PerturbedSample] = []
    dev: list[PerturbedSample] = []
    test: list[PerturbedSample] = []

    for s in samples:
        bucket = int(hashlib.sha256(s.doc_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if bucket < train_ratio:
            train.append(s)
        elif bucket < train_ratio + dev_ratio:
            dev.append(s)
        else:
            test.append(s)

    return train, dev, test
