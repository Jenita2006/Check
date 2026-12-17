#!/usr/bin/env python3
"""Evaluation & ablation runner for SatyaCheck.

Reports precision, recall, F1, false-positive rate, and p50/p95 latency
for the full pipeline and with each check removed in turn.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.db import init_db
from app.schemas.verify import VerifyRequest
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.verify.service import VerificationService
from ml.data.loaders import EvalExample, load_handwritten_sanity_cases, load_jsonl


def compute_metrics(
    examples: list[EvalExample],
    predictions: list[bool],
    latencies_ms: list[float],
) -> dict[str, float | int]:
    tp = sum(1 for ex, p in zip(examples, predictions) if ex.is_hallucinated and p)
    fp = sum(1 for ex, p in zip(examples, predictions) if not ex.is_hallucinated and p)
    fn = sum(1 for ex, p in zip(examples, predictions) if ex.is_hallucinated and not p)
    tn = sum(1 for ex, p in zip(examples, predictions) if not ex.is_hallucinated and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat) if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
    p95 = sorted_lat[p95_idx] if sorted_lat else 0.0

    return {
        "n": len(examples),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
    }


def evaluate_config(
    service: VerificationService,
    examples: list[EvalExample],
    *,
    enable_nli: bool = True,
    enable_rules: bool = True,
    enable_spans: bool = True,
    enable_citations: bool = True,
    enable_self_contradiction: bool = True,
) -> dict[str, float | int]:
    preds: list[bool] = []
    latencies: list[float] = []
    for ex in examples:
        resp = service.verify(
            VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
            enable_nli=enable_nli,
            enable_rules=enable_rules,
            enable_spans=enable_spans,
            enable_citations=enable_citations,
            enable_self_contradiction=enable_self_contradiction,
            persist=False,
        )
        is_flagged = resp.verdict != "trustworthy" or resp.hallucination_probability >= 0.5
        preds.append(is_flagged)
        latencies.append(resp.latency_ms)
    return compute_metrics(examples, preds, latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SatyaCheck evaluation & ablations.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional JSONL dataset path")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.dataset is not None:
        examples = load_jsonl(args.dataset, dataset_source=args.dataset.stem)
        dataset_label = str(args.dataset)
    else:
        examples = load_handwritten_sanity_cases()
        dataset_label = "handwritten_sanity_cases (NOT an official benchmark)"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "eval.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        models_loaded = registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        configs = [
            ("full_pipeline", {}),
            ("ablation_no_nli", {"enable_nli": False}),
            ("ablation_no_rules", {"enable_rules": False}),
            ("ablation_no_spans", {"enable_spans": False}),
            ("ablation_no_citations", {"enable_citations": False}),
            ("ablation_no_self_contradiction", {"enable_self_contradiction": False}),
        ]

        results = {
            "dataset": dataset_label,
            "models_loaded": models_loaded,
            "runs": {
                name: evaluate_config(service, examples, **kwargs)
                for name, kwargs in configs
            },
        }

    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
