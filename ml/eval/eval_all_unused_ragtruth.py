#!/usr/bin/env python3
"""Evaluate the final SatyaCheck verification logic on ALL unused RAGTruth test rows
(skip_first=920), reporting Precision, Recall, F1, and FPR with 95% CIs, split by task_type.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.db import init_db
from app.schemas.verify import VerifyRequest
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.verify.service import VerificationService


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def f1_bootstrap_ci(truths: list[bool], preds: list[bool], n_boot: int = 1000) -> tuple[float, float]:
    if not truths:
        return (0.0, 0.0)
    rng = random.Random(42)
    n = len(truths)
    f1s: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        tp = sum(1 for i in idxs if truths[i] and preds[i])
        fp = sum(1 for i in idxs if not truths[i] and preds[i])
        fn = sum(1 for i in idxs if truths[i] and not preds[i])
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    f1s.sort()
    return (round(f1s[int(0.025 * n_boot)], 4), round(f1s[int(0.975 * n_boot)], 4))


def summarize_group(rows: list[tuple[bool, bool, float]]) -> dict[str, object]:
    truths = [t for t, _, _ in rows]
    preds = [p for _, p, _ in rows]
    lats = sorted(lat for _, _, lat in rows)

    tp = sum(1 for t, p in zip(truths, preds) if t and p)
    fp = sum(1 for t, p in zip(truths, preds) if not t and p)
    fn = sum(1 for t, p in zip(truths, preds) if t and not p)
    tn = sum(1 for t, p in zip(truths, preds) if not t and not p)

    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    p50 = round(statistics.median(lats), 2) if lats else 0.0
    p95 = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else 0.0

    return {
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "precision_95ci": list(wilson_ci(tp, tp + fp)),
        "recall": rec,
        "recall_95ci": list(wilson_ci(tp, tp + fn)),
        "f1": f1,
        "f1_95ci": list(f1_bootstrap_ci(truths, preds)),
        "false_positive_rate": fpr,
        "fpr_95ci": list(wilson_ci(fp, fp + tn)),
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
    }


def main() -> None:
    ragtruth_dir = ROOT / "ml" / "data" / "ragtruth"
    sources: dict[str, tuple[str, str]] = {}
    with (ragtruth_dir / "source_info.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            task_type = str(row.get("task_type", "unknown"))
            info = row.get("source_info", "")
            ctx = "\n".join(f"{k}: {v}" for k, v in info.items()) if isinstance(info, dict) else str(info)
            sources[sid] = (ctx, task_type)

    rows_to_eval: list[tuple[str, str, str, bool]] = []
    seen_test = 0
    with (ragtruth_dir / "response.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            seen_test += 1
            if seen_test <= 920:
                continue
            sid = str(row["source_id"])
            ctx, task_type = sources.get(sid, ("", "unknown"))
            if not ctx.strip():
                continue
            rows_to_eval.append(
                (task_type, str(row["response"]), ctx, bool(row.get("labels", [])))
            )

    by_task: dict[str, list[tuple[bool, bool, float]]] = defaultdict(list)
    all_rows: list[tuple[bool, bool, float]] = []
    resp_lens: list[int] = []
    ctx_lens: list[int] = []
    budget_hits = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "all_unused.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)

        for idx, (task_type, resp_text, ctx_text, is_hal) in enumerate(rows_to_eval, start=1):
            resp_lens.append(len(resp_text))
            ctx_lens.append(len(ctx_text))
            res = service.verify(
                VerifyRequest(response_text=resp_text[:49000], source_context=[ctx_text]),
                persist=False,
            )
            if res.verdict == "partially_reliable" and res.recommendation == "HUMAN_REVIEW":
                budget_hits += 1
            pred = res.verdict != "trustworthy"
            item = (is_hal, pred, res.latency_ms)
            by_task[task_type].append(item)
            all_rows.append(item)
            if idx % 200 == 0:
                print(f"Processed {idx}/{len(rows_to_eval)} rows...", flush=True)

    report = {
        "dataset": "ParticleMedia/RAGTruth (all unused split=='test' rows after offset=920)",
        "total_rows": len(all_rows),
        "budget_exceeded_count": budget_hits,
        "response_chars": {
            "median": int(statistics.median(resp_lens)),
            "p95": sorted(resp_lens)[int(0.95 * len(resp_lens))],
            "max": max(resp_lens),
        },
        "context_chars": {
            "median": int(statistics.median(ctx_lens)),
            "p95": sorted(ctx_lens)[int(0.95 * len(ctx_lens))],
            "max": max(ctx_lens),
        },
        "overall": summarize_group(all_rows),
        "by_task_type": {k: summarize_group(v) for k, v in sorted(by_task.items())},
    }
    out = ROOT / "ml" / "eval" / "ragtruth_all_unused_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
