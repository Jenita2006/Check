#!/usr/bin/env python3
"""Calibrate SatyaCheck's LogisticRegression scorer on RAGTruth train/dev split
and evaluate uncalibrated vs. calibrated on the held-out RAGTruth test split.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.db import init_db
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.scoring.calibrator import load_calibrator
from app.services.verify.service import VerificationService
from ml.data.loaders import EvalExample
from ml.eval.run import compute_metrics
from ml.train.calibrate_scorer import train_and_save_calibrator


def load_ragtruth_splits(
    ragtruth_dir: Path,
    max_dev: int = 250,
    max_test: int = 150,
    test_offset: int = 120,
) -> tuple[list[EvalExample], list[EvalExample]]:
    source_path = ragtruth_dir / "source_info.jsonl"
    resp_path = ragtruth_dir / "response.jsonl"
    if not source_path.exists() or not resp_path.exists():
        raise FileNotFoundError(f"RAGTruth files not found in {ragtruth_dir}")

    sources: dict[str, str] = {}
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            info = row.get("source_info", "")
            if isinstance(info, dict):
                ctx = "\n".join(f"{k}: {v}" for k, v in info.items())
            elif isinstance(info, list):
                ctx = "\n".join(str(x) for x in info)
            else:
                ctx = str(info)
            sources[sid] = ctx

    dev_examples: list[EvalExample] = []
    test_examples: list[EvalExample] = []
    seen_test = 0
    with resp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            ctx = sources.get(sid, "")
            if not ctx.strip():
                continue
            ex = EvalExample(
                example_id=str(row["id"]),
                doc_id=sid,
                response_text=str(row["response"]),
                source_context=[ctx],
                is_hallucinated=bool(row.get("labels", [])),
                dataset_source="ragtruth",
            )
            if row.get("split") == "train" and len(dev_examples) < max_dev:
                dev_examples.append(ex)
            elif row.get("split") == "test":
                if seen_test < test_offset:
                    seen_test += 1
                    continue
                if len(test_examples) < max_test:
                    test_examples.append(ex)
            if len(dev_examples) >= max_dev and len(test_examples) >= max_test:
                break

    # Verify zero doc_id leakage between dev and held-out test
    dev_docs = {e.doc_id for e in dev_examples}
    test_docs = {e.doc_id for e in test_examples}
    overlap = dev_docs & test_docs
    if overlap:
        test_examples = [e for e in test_examples if e.doc_id not in overlap]

    return dev_examples, test_examples


def extract_feature_vector(resp: VerifyResponse) -> list[float]:
    checkable = [c for c in resp.claims if c.claim_type in ("factual", "inference")]
    n = max(1, len(checkable))
    share_sup = sum(1 for c in checkable if c.status == "SUPPORTED") / n
    share_con = sum(1 for c in checkable if c.status == "CONTRADICTED") / n
    share_unsup = sum(1 for c in checkable if c.status == "UNSUPPORTED") / n
    share_unver = sum(1 for c in checkable if c.status == "UNVERIFIABLE") / n

    max_contra = 1.0 if share_con > 0 else 0.0
    span_cov = sum(
        (fs.end_char or 0) - (fs.start_char or 0)
        for fs in resp.flagged_spans
        if fs.check == "span_detector"
    ) / max(1, sum(len(c.text) for c in resp.claims))
    rule_fail = sum(1 for fs in resp.flagged_spans if (fs.check or "").startswith("rule_")) / n
    cit_fail = sum(1 for fs in resp.flagged_spans if (fs.check or "").startswith("citation_")) / n
    ret_scores = [
        float(c.evidence[0].get("retrieval_score", 0.0))
        for c in checkable
        if c.evidence
    ]
    ret_q = (sum(ret_scores) / len(ret_scores)) if ret_scores else 0.0
    return [share_sup, share_con, share_unsup, share_unver, max_contra, min(1.0, span_cov), min(1.0, rule_fail), min(1.0, cit_fail), ret_q]


def eval_split(service: VerificationService, examples: list[EvalExample]) -> dict[str, object]:
    preds: list[bool] = []
    probs: list[float] = []
    latencies: list[float] = []
    for ex in examples:
        resp = service.verify(
            VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
            persist=False,
        )
        preds.append(resp.verdict != "trustworthy" or resp.hallucination_probability >= 0.5)
        probs.append(resp.hallucination_probability)
        latencies.append(resp.latency_ms)

    metrics = compute_metrics(examples, preds, latencies)
    y_true = [1 if e.is_hallucinated else 0 for e in examples]
    metrics["brier_score"] = round(float(brier_score_loss(y_true, probs)), 4)
    return metrics


def main() -> None:
    ragtruth_dir = ROOT / "ml" / "data" / "ragtruth"
    dev_ex, test_ex = load_ragtruth_splits(ragtruth_dir, max_dev=250, max_test=150, test_offset=120)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "ragtruth_cal.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        # 1. Extract features on 250 dev examples & fit calibrated LogisticRegression
        dev_X: list[list[float]] = []
        dev_y: list[int] = []
        for ex in dev_ex:
            resp = service.verify(
                VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
                persist=False,
            )
            dev_X.append(extract_feature_vector(resp))
            dev_y.append(1 if ex.is_hallucinated else 0)

        cal_path = ROOT / "models" / "calibrator.joblib"
        train_and_save_calibrator(dev_X, dev_y, cal_path)

        # 2. Evaluate once on fresh held-out test split (uncalibrated vs calibrated vs flag-everything)
        registry.calibrator = None
        uncal_metrics = eval_split(service, test_ex)

        registry.calibrator = load_calibrator(ROOT / "models")
        cal_metrics = eval_split(service, test_ex)

        flag_all_metrics = compute_metrics(test_ex, [True] * len(test_ex), [0.0] * len(test_ex))

    report = {
        "dataset": "ParticleMedia/RAGTruth (250 train->dev, 150 fresh held-out test after offset=120)",
        "dev_n": len(dev_ex),
        "test_n": len(test_ex),
        "dev_pos_rate": round(sum(1 for e in dev_ex if e.is_hallucinated) / len(dev_ex), 4),
        "test_pos_rate": round(sum(1 for e in test_ex if e.is_hallucinated) / len(test_ex), 4),
        "flag_everything_baseline": flag_all_metrics,
        "heldout_uncalibrated": uncal_metrics,
        "heldout_calibrated": cal_metrics,
    }
    out_path = ROOT / "ml" / "eval" / "ragtruth_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
