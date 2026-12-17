# SatyaCheck Evaluation Report

## Status of Official Organiser Benchmark & Harness
- **Organiser Datasets & Harness:** **NOT RECEIVED** in `reference/`.

## Dev-Split False-Positive Diagnosis (`ml/eval/diagnose_dev_fp.py`)
Inspected 170 faithful responses from `ParticleMedia/RAGTruth` (`split == "train"`):
- `rule_negation_mismatch`: 738 false flags (caused by checking negation against the full 200-token chunk instead of the closest matching sentence)
- `insufficient_evidence`: 110
- `span_detector`: 97
- `self_contradiction`: 80
- `nli_contradiction`: 23
- `rule_number_mismatch`: 16
- `rule_unverified_number`: 8

**Fixes applied on dev:**
1. Scoped `rule_negation_mismatch` in `rules.py` to the closest matching sentence (`>= 50%` overlap, `>= 2` shared non-negation tokens) and prevented heuristic negation from overriding high-confidence NLI entailment (`>= 0.65`).
2. Updated the verbatim-in-evidence span filter in `service.py` so spans containing digits are never suppressed by substring matching (verified by `test_numeric_entity_unit_binding_60_computers`).
3. Tuned `thresholds.yaml` (`nli.entailment_threshold = 0.40`, `nli.contradiction_threshold = 0.75`), `SpanDetector(threshold=0.80)`, and `scorer.py` (`trustworthy` allows `share_unsup <= 0.15`, `share_unver <= 0.25`).

## Fresh Held-Out RAGTruth Evaluation (`ml/eval/ragtruth_report.json`)
Calibrated on **250** `split == "train"` dev responses (`dev_pos_rate = 0.32`), then evaluated **once** on **150** fresh `split == "test"` held-out responses (`test_offset = 120`, `test_pos_rate = 0.24`, zero `source_id` overlap):

| System | Precision | Recall | F1 | FPR | Brier Score | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Flag-everything baseline | 0.2400 | 1.0000 | 0.3871 | 1.0000 | — | — |
| SatyaCheck (uncalibrated) | 0.2449 | 1.0000 | 0.3934 | 0.9737 | 0.5257 | 4893.73 |
| SatyaCheck (calibrated, 250 dev) | 0.2449 | 1.0000 | 0.3934 | 0.9737 | **0.2937** | 4878.17 |

- **What improved:** Calibration on 250 dev responses reduced held-out Brier score from `0.5257` to **`0.2937`**.
- **What remains open:** Binary FPR (`verdict != "trustworthy"` or `hallucination_probability >= 0.5`) is still `0.9737` on long multi-sentence RAGTruth summaries because NLI returns `neutral` (`insufficient_evidence`) on paraphrased sentences above `share_unsup > 0.15`. Fine-tuning the ModernBERT span detector on RAGTruth (`ml/train/train_span_detector.ipynb`) and tuning response-level classification on `hallucination_probability` are required to bring FPR down.

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
