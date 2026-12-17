# SatyaCheck Evaluation Report

## Status of Official Benchmark & Harness
- **Organiser Datasets & Harness:** **NOT RECEIVED** in `reference/`.
- Per project rules, hand-written sanity cases are **not** reported as benchmark accuracy numbers.

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
This outputs precision, recall, F1, false-positive rate, and p50/p95 latency for:
- `full_pipeline`
- `ablation_no_nli`
- `ablation_no_rules`
- `ablation_no_spans`
- `ablation_no_citations`
- `ablation_no_self_contradiction`

## Sanity Check Run (Phase 3)
On 6 hand-written sanity cases (`ml/data/loaders.py`) with `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L6-v2` loaded:
- `p50_latency_ms`: 123.36 ms, `p95_latency_ms`: 507.47 ms.
- Removing deterministic rules (`ablation_no_rules`) dropped recall from 1.0 to 0.5 on those sanity cases.
