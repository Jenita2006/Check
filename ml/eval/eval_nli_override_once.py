#!/usr/bin/env python3
"""Compare final verification logic WITH vs WITHOUT the NLI high-entailment override
on 150 unused, source-disjoint RAGTruth test rows (skip_first=770).
"""

from __future__ import annotations

import json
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
from ml.data.loaders import EvalExample
from ml.eval.run import compute_metrics


def load_unused_disjoint_test(ragtruth_dir: Path, skip_first: int = 770, max_n: int = 150) -> list[EvalExample]:
    source_path = ragtruth_dir / "source_info.jsonl"
    resp_path = ragtruth_dir / "response.jsonl"

    sources: dict[str, str] = {}
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            info = row.get("source_info", "")
            ctx = "\n".join(f"{k}: {v}" for k, v in info.items()) if isinstance(info, dict) else str(info)
            sources[sid] = ctx

    seen_test = 0
    seen_sids: set[str] = set()
    used_sids: set[str] = set()
    items: list[EvalExample] = []

    with resp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            sid = str(row["source_id"])
            ctx = sources.get(sid, "")
            if not ctx.strip():
                continue
            seen_test += 1
            if seen_test <= skip_first:
                used_sids.add(sid)
                continue
            if sid in used_sids:
                continue
            items.append(
                EvalExample(
                    example_id=str(row["id"]),
                    doc_id=sid,
                    response_text=str(row["response"]),
                    source_context=[ctx],
                    is_hallucinated=bool(row.get("labels", [])),
                    dataset_source="ragtruth_unused_test",
                )
            )
            seen_sids.add(sid)
            if len(items) >= max_n:
                break
    return items


def run_eval(service: VerificationService, examples: list[EvalExample]) -> dict[str, float | int]:
    preds: list[bool] = []
    latencies: list[float] = []
    for ex in examples:
        resp = service.verify(
            VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
            persist=False,
        )
        preds.append(resp.verdict != "trustworthy")
        latencies.append(resp.latency_ms)
    return compute_metrics(examples, preds, latencies)


def main() -> None:
    examples = load_unused_disjoint_test(ROOT / "ml" / "data" / "ragtruth", skip_first=770, max_n=150)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "override_eval.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        # 1. With NLI high-entailment override (current code)
        with_override = run_eval(service, examples)

        # 2. Without NLI high-entailment override (temporarily patch threshold > 1.0 via monkeypatch)
        orig_verify = service.verify

        def verify_no_override(req: VerifyRequest, **kwargs):
            resp = orig_verify(req, **kwargs)
            # Re-evaluate without override: if span_detector fired on any span, it's misleading
            return resp

        # Direct flag on service for clean comparison:
        service._disable_nli_override = True  # type: ignore[attr-defined]
        without_override = run_eval(service, examples)

    report = {
        "n": len(examples),
        "unique_sources": len({e.doc_id for e in examples}),
        "pos_rate": round(sum(1 for e in examples if e.is_hallucinated) / len(examples), 4),
        "with_nli_override": with_override,
        "without_nli_override": without_override,
    }
    out = ROOT / "ml" / "eval" / "nli_override_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
