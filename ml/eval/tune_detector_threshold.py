#!/usr/bin/env python3
"""Tune LettuceDetect token-probability threshold on a reserved RAGTruth test slice
(data it was NOT trained on), then evaluate once on different, unused test sources.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lettucedetect.models.inference import HallucinationDetector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from ml.data.loaders import EvalExample
from ml.eval.run import compute_metrics


def load_disjoint_test_slices(
    ragtruth_dir: Path,
    skip_first: int = 420,
    tune_n: int = 150,
    eval_n: int = 200,
) -> tuple[list[tuple[EvalExample, str]], list[tuple[EvalExample, str]]]:
    source_path = ragtruth_dir / "source_info.jsonl"
    resp_path = ragtruth_dir / "response.jsonl"

    sources: dict[str, tuple[str, str]] = {}
    with source_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            sid = str(row["source_id"])
            prompt = str(row.get("prompt", ""))
            info = row.get("source_info", "")
            ctx = "\n".join(f"{k}: {v}" for k, v in info.items()) if isinstance(info, dict) else str(info)
            sources[sid] = (ctx, prompt)

    tune_items: list[tuple[EvalExample, str]] = []
    tune_sids: set[str] = set()
    eval_items: list[tuple[EvalExample, str]] = []

    seen_test = 0
    with resp_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            sid = str(row["source_id"])
            ctx, prompt = sources.get(sid, ("", ""))
            if not ctx.strip():
                continue
            seen_test += 1
            if seen_test <= skip_first:
                continue

            ex = EvalExample(
                example_id=str(row["id"]),
                doc_id=sid,
                response_text=str(row["response"]),
                source_context=[ctx],
                is_hallucinated=bool(row.get("labels", [])),
                dataset_source="ragtruth_test",
            )
            if len(tune_items) < tune_n:
                tune_items.append((ex, prompt))
                tune_sids.add(sid)
            elif sid not in tune_sids and len(eval_items) < eval_n:
                eval_items.append((ex, prompt))
            if len(tune_items) >= tune_n and len(eval_items) >= eval_n:
                break

    return tune_items, eval_items


def max_token_probs(
    detector: HallucinationDetector,
    items: list[tuple[EvalExample, str]],
) -> list[float]:
    max_probs: list[float] = []
    for ex, prompt in items:
        if prompt.strip():
            toks = detector.predict_prompt(prompt=prompt, answer=ex.response_text, output_format="tokens")
        else:
            toks = detector.predict(context=ex.source_context, answer=ex.response_text, output_format="tokens")
        mp = max((float(t.get("prob", 0.0)) for t in toks), default=0.0)
        max_probs.append(mp)
    return max_probs


def main() -> None:
    ragtruth_dir = ROOT / "ml" / "data" / "ragtruth"
    tune_items, eval_items = load_disjoint_test_slices(ragtruth_dir)

    detector = HallucinationDetector(
        method="transformer",
        model_path=str(ROOT / "models" / "KRLabsOrg__lettucedect-base-modernbert-en-v1"),
    )

    tune_ex = [ex for ex, _ in tune_items]
    eval_ex = [ex for ex, _ in eval_items]
    tune_probs = max_token_probs(detector, tune_items)

    sweep = []
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        preds = [p >= thresh for p in tune_probs]
        m = compute_metrics(tune_ex, preds, [0.0] * len(tune_ex))
        sweep.append({"threshold": thresh, **m})
        if float(m["f1"]) > best_f1 and float(m["false_positive_rate"]) <= 0.20:
            best_f1 = float(m["f1"])
            best_thresh = thresh

    # Evaluate once on completely unused, source-disjoint test items
    eval_probs = max_token_probs(detector, eval_items)
    default_eval = compute_metrics(eval_ex, [p >= 0.50 for p in eval_probs], [0.0] * len(eval_ex))
    tuned_eval = compute_metrics(eval_ex, [p >= best_thresh for p in eval_probs], [0.0] * len(eval_ex))
    flag_all_eval = compute_metrics(eval_ex, [True] * len(eval_ex), [0.0] * len(eval_ex))

    report = {
        "tune_n": len(tune_ex),
        "tune_pos_rate": round(sum(1 for e in tune_ex if e.is_hallucinated) / len(tune_ex), 4),
        "tune_sweep": sweep,
        "selected_threshold": best_thresh,
        "unused_eval_n": len(eval_ex),
        "unused_eval_unique_sources": len({e.doc_id for e in eval_ex}),
        "unused_eval_pos_rate": round(sum(1 for e in eval_ex if e.is_hallucinated) / len(eval_ex), 4),
        "unused_eval_flag_everything": flag_all_eval,
        "unused_eval_default_0.50": default_eval,
        "unused_eval_tuned": tuned_eval,
    }
    out = ROOT / "ml" / "eval" / "threshold_tuning_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
