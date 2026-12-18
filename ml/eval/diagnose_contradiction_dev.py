#!/usr/bin/env python3
"""On 200 RAGTruth dev rows (split == 'train'):
1. Count false-positive flags by check (rule_number_mismatch, nli_contradiction, self_contradiction, span_detector).
2. Compare A (detector only), B (detector + entity/unit number mismatch), C (current logic).
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.db import init_db
from app.schemas.verify import VerifyRequest
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.verify.service import VerificationService
from ml.eval.ablation_ragtruth_dev import load_ragtruth_dev_with_prompts
from ml.eval.run import compute_metrics


def main() -> None:
    dev_items = load_ragtruth_dev_with_prompts(ROOT / "ml" / "data" / "ragtruth", max_dev=200)
    examples = [ex for ex, _ in dev_items]

    fp_by_check: Counter[str] = Counter()
    preds_A: list[bool] = []
    preds_B: list[bool] = []
    preds_C: list[bool] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "diag_c.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        for ex in examples:
            resp = service.verify(
                VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
                persist=False,
            )
            checks = {fs.check or "unknown" for fs in resp.flagged_spans}
            has_span = "span_detector" in checks
            has_num = "rule_number_mismatch" in checks

            if not ex.is_hallucinated:
                for fs in resp.flagged_spans:
                    fp_by_check[fs.check or "unknown"] += 1

            preds_A.append(has_span)
            preds_B.append(has_span or has_num)
            preds_C.append(resp.verdict != "trustworthy")

    zeros = [0.0] * len(examples)
    report = {
        "dev_n": len(examples),
        "dev_pos_rate": round(sum(1 for e in examples if e.is_hallucinated) / len(examples), 4),
        "false_positive_flags_by_check": dict(fp_by_check.most_common()),
        "A_detector_only": compute_metrics(examples, preds_A, zeros),
        "B_detector_plus_number_mismatch": compute_metrics(examples, preds_B, zeros),
        "C_current_logic": compute_metrics(examples, preds_C, zeros),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
