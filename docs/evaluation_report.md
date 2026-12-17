# SatyaCheck Evaluation Report

## Status of Official Organiser Benchmark & Harness
- **Organiser Datasets & Harness:** **NOT RECEIVED** in `reference/`.
- Per project rules, hand-written sanity cases are **not** reported as benchmark accuracy numbers.

## RAGTruth Held-Out Evaluation & Calibration (`ml/eval/ragtruth_report.json`)
Evaluated on `ParticleMedia/RAGTruth` with strict document-level splitting (`split == "train"` → 120 dev examples for `CalibratedClassifierCV(LogisticRegression)`, `split == "test"` → 120 held-out test examples, zero `source_id` overlap):

| Metric | Held-out Uncalibrated | Held-out Calibrated |
|---|---:|---:|
| `n` | 120 | 120 |
| `brier_score` (lower is better) | 0.6766 | **0.3405** |
| `recall` | 1.0000 | 1.0000 |
| `precision` | 0.2689 | 0.2689 |
| `f1` | 0.4238 | 0.4238 |
| `false_positive_rate` (any-span-flagged) | 0.9886 | 0.9886 |
| `p50_latency_ms` | 2134.52 | 2344.18 |
| `p95_latency_ms` | 5115.91 | 5496.43 |

- **Calibration impact:** Sigmoid-calibrated logistic regression cut the held-out Brier score nearly in half (`0.6766 → 0.3405`).
- **Latency:** `p95 = 5.50 s` on CPU across multi-paragraph RAGTruth responses (< 10 s target).
- **FPR note:** Using `any flagged span` as the binary trigger on long multi-sentence summaries flags at least one sentence in most responses; fine-tuning the ModernBERT span detector on RAGTruth (`ml/train/train_span_detector.ipynb`) is the next step to reduce span-level false positives.

## Hand-Written Sanity Cases (`ml/eval/sanity_eval.json`)
On 6 hand-written sanity cases (not a benchmark) after adding the verbatim-in-evidence span guard:
- `precision = 1.0`, `recall = 1.0`, `f1 = 1.0`, `false_positive_rate = 0.0`, `p50_latency_ms = 80.28`, `p95_latency_ms = 2199.39`.

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
