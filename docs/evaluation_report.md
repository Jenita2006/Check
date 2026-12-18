# SatyaCheck Evaluation Report

## Status of Official Organiser Benchmark & Harness
- **Organiser Datasets & Harness:** **NOT RECEIVED** in `reference/`.

## Pooled Unused RAGTruth Test Evaluation (`ml/eval/ragtruth_all_unused_report.json`)
Evaluated on **all `1,780` unused `split == "test"` rows** (`offset > 920`, zero overlap with calibration or prior test slices; `response_chars` median `791`, p95 `1,463`, max `2,024`; `context_chars` median `1,847`, p95 `3,552`, max `5,533`; `3` rows hit the `7.5s` time budget and returned `HUMAN_REVIEW`):

| Group | n | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) | FPR (95% CI) | p50 (ms) | p95 (ms) |
|---|---:|---|---|---|---|---:|---:|
| **Overall** | **1,780** | **0.7643** `[0.7337, 0.7924]` | **0.8444** `[0.8162, 0.8689]` | **0.8024** `[0.7783, 0.8235]` | **0.1793** `[0.1573, 0.2036]` | 2425.44 | **5388.04** |
| `Data2txt` | 880 | 0.8792 `[0.8497, 0.9036]` | 0.8746 `[0.8447, 0.8993]` | 0.8769 `[0.8566, 0.8967]` | 0.2166 `[0.1746, 0.2654]` | 3577.30 | 6290.69 |
| `QA` | 900 | 0.4937 `[0.4309, 0.5567]` | 0.7375 `[0.6643, 0.7995]` | 0.5915 `[0.5313, 0.6475]` | 0.1635 `[0.1386, 0.1919]` | 1225.16 | 2962.02 |

- `95%` CIs: Wilson score intervals for Precision, Recall, and FPR; 1,000-sample bootstrap for F1.
- `p95` latency is **`5.39 s`** overall (`6.29 s` on `Data2txt`, `2.96 s` on `QA`), well under the `10 s` requirement.

## Docker Longest-100 Stress Timing (`10` CPUs, `7.653 GiB` RAM)
On the `100` longest RAGTruth `test` rows (`4,602–7,255` total chars) via `POST http://localhost:8000/api/v1/verify` with `max_verify_seconds: 6.0` and non-blocking thread shutdown:
- **`p50`:** `6.256 s`, **`p95`:** `8.263 s`, **`max`:** `9.200 s` (`all_under_10s = true`; `100/100` hit the `6.0 s` wall-clock budget and returned partial `HUMAN_REVIEW` results with `unfinished_checks`: `span_detector`=41, `nli,span_detector`=55, `nli,self_contradiction,span_detector`=3, `retrieval,nli,self_contradiction,span_detector`=1).

## Local Sanity Harness (`satya_tools/evaluate.py` against Docker)
On `satya_tools/sample_cases.jsonl` (`10` cases, not the official harness): `Precision = 1.000`, `Recall = 1.000`, `F1 = 1.000`, `FPR = 0.000`, `p50 = 0.36s`, `p95 = 0.97s`.

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
