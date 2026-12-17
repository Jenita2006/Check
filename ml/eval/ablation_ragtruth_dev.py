#!/usr/bin/env python3
"""Run 4-way ablation on a RAGTruth dev split (split == 'train'):
A. LettuceDetect alone (official library API, full source context + question, default decision rule)
B. A + number mismatch rule
C. A + B + NLI contradiction (neutral does NOT flag)
D. Current full VerificationService
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from lettucedetect.models.inference import HallucinationDetector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.db import init_db
from app.schemas.verify import VerifyRequest
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.verify.claims import split_into_claims
from app.services.verify.nli import NLIChecker
from app.services.verify.rules import check_rules
from app.services.verify.service import VerificationService
from ml.data.loaders import EvalExample
from ml.eval.run import compute_metrics


def load_ragtruth_dev_with_prompts(ragtruth_dir: Path, max_dev: int = 200) -> list[tuple[EvalExample, str]]:
    source_path = ragtruth_dir / "source_info.jsonl"
    resp_path = ragtruth_dir / "response.jsonl"

    sources: dict[str, tuple[str, str]] = {}
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            prompt = str(row.get("prompt", ""))
            info = row.get("source_info", "")
            if isinstance(info, dict):
                ctx = "\n".join(f"{k}: {v}" for k, v in info.items())
            elif isinstance(info, list):
                ctx = "\n".join(str(x) for x in info)
            else:
                ctx = str(info)
            sources[sid] = (ctx, prompt)

    items: list[tuple[EvalExample, str]] = []
    with resp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            sid = str(row["source_id"])
            ctx, prompt = sources.get(sid, ("", ""))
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
            items.append((ex, prompt))
            if len(items) >= max_dev:
                break
    return items


def main() -> None:
    ragtruth_dir = ROOT / "ml" / "data" / "ragtruth"
    dev_items = load_ragtruth_dev_with_prompts(ragtruth_dir, max_dev=200)
    examples = [ex for ex, _ in dev_items]

    detector = HallucinationDetector(
        method="transformer",
        model_path=str(ROOT / "models" / "KRLabsOrg__lettucedect-base-modernbert-en-v1"),
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "abl.db"
        init_db(db_path)
        registry = ModelRegistry(models_dir=ROOT / "models")
        registry.load_startup_models()
        ingestion = IngestionService(data_dir=tmp_path / "data", db_path=db_path)
        service = VerificationService(registry=registry, ingestion_service=ingestion, db_path=db_path)
        nli = NLIChecker(registry)

        preds_A: list[bool] = []
        preds_B: list[bool] = []
        preds_C: list[bool] = []
        preds_D: list[bool] = []

        for ex, prompt in dev_items:
            ctx = ex.source_context[0]
            # A: LettuceDetect official library API
            if prompt.strip():
                spans_a = detector.predict_prompt(prompt=prompt, answer=ex.response_text, output_format="spans")
            else:
                spans_a = detector.predict(context=[ctx], answer=ex.response_text, output_format="spans")
            flag_a = len(spans_a) > 0
            preds_A.append(flag_a)

            # B: A + number mismatch rule (without negation rule)
            flag_num = False
            claims = [c for c in split_into_claims(ex.response_text) if c.claim_type in ("factual", "inference")]
            for c in claims:
                rr = check_rules(c.text, ctx)
                if rr.check_name == "rule_number_mismatch":
                    flag_num = True
                    break
            flag_b = flag_a or flag_num
            preds_B.append(flag_b)

            # C: A + B + NLI contradiction (neutral does NOT flag)
            flag_nli = False
            if not flag_b and claims:
                pairs = [(ctx, c.text) for c in claims]
                nli_scores = nli.predict_batch(pairs)
                if any(s.contradiction >= 0.75 and s.contradiction > s.entailment for s in nli_scores):
                    flag_nli = True
            preds_C.append(flag_b or flag_nli)

            # D: Current full system
            resp_d = service.verify(
                VerifyRequest(response_text=ex.response_text, source_context=ex.source_context),
                persist=False,
            )
            preds_D.append(resp_d.verdict != "trustworthy" or resp_d.hallucination_probability >= 0.5)

    zeros = [0.0] * len(examples)
    report = {
        "dev_n": len(examples),
        "dev_pos_rate": round(sum(1 for e in examples if e.is_hallucinated) / len(examples), 4),
        "A_lettucedect_only": compute_metrics(examples, preds_A, zeros),
        "B_A_plus_number_rule": compute_metrics(examples, preds_B, zeros),
        "C_A_plus_B_plus_nli_contradiction": compute_metrics(examples, preds_C, zeros),
        "D_current_full_system": compute_metrics(examples, preds_D, zeros),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
