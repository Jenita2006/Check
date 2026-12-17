#!/usr/bin/env python3
"""Diagnose false positives by check type on a RAGTruth dev split (split == 'train')."""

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
from ml.train.run_ragtruth_calibration import load_ragtruth_splits


def main() -> None:
    dev_ex, _ = load_ragtruth_splits(ROOT / "ml" / "data" / "ragtruth", max_dev=250, max_test=0)
    faithful_dev = [e for e in dev_ex if not e.is_hallucinated]

    check_counts: Counter[str] = Counter()
    examples_shown: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "diag.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        for ex in faithful_dev:
            resp = service.verify(
                VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
                persist=False,
            )
            if resp.flagged_spans:
                for fs in resp.flagged_spans:
                    check_counts[fs.check or "unknown"] += 1
                if len(examples_shown) < 10:
                    examples_shown.append(
                        {
                            "example_id": ex.example_id,
                            "verdict": resp.verdict,
                            "reliability_score": resp.reliability_score,
                            "flags": [
                                {"check": fs.check, "text": fs.text[:100], "reason": fs.reason[:180]}
                                for fs in resp.flagged_spans[:3]
                            ],
                        }
                    )

    out = {
        "faithful_dev_count": len(faithful_dev),
        "false_positive_flags_by_check": dict(check_counts.most_common()),
        "sample_10_false_positives": examples_shown,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
