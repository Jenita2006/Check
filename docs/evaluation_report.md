# SatyaCheck Evaluation Report

## Status of Official Organiser Benchmark & Harness
- **Organiser Datasets & Harness:** **NOT RECEIVED** in `reference/`.

## 4-Way RAGTruth Dev-Split Ablation (`ml/eval/ablation_ragtruth_dev.py`)
Evaluated on **200** `ParticleMedia/RAGTruth` (`split == "train"`, `dev_pos_rate = 0.34`):

| Configuration | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| **A. LettuceDetect alone** (`lettucedetect==0.3.0`, full context + prompt, default rule) | **0.9839** | 0.8971 | **0.9385** | **0.0076** |
| **B. A + number mismatch rule** | 0.7949 | 0.9118 | 0.8493 | 0.1212 |
| **C. A + B + NLI contradiction** | 0.7848 | 0.9118 | 0.8435 | 0.1288 |
| **D. Previous full system** | 0.3434 | 1.0000 | 0.5113 | 0.9848 |

**Decision applied from ablation:**
- Made **A (`lettucedetect`)** the primary verdict driver (`trustworthy` vs `misleading`/`fabricated`).
- Disabled NLI `neutral` self-flagging and disabled the heuristic negation rule when NLI is loaded.
- Kept `rule_number_mismatch`, `nli_contradiction`, `self_contradiction`, and `citation_*` in `claims[]` / `flagged_spans[]` for explanations.

## Fresh Unused Held-Out RAGTruth Evaluation (`ml/eval/ragtruth_report.json`)
Calibrated on **250** `split == "train"` dev responses (`dev_pos_rate = 0.32`), then evaluated **once** on **150** unused `split == "test"` held-out responses (`test_offset = 270`, `test_pos_rate = 0.22`):

| System | Precision | Recall | F1 | FPR | Brier Score | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Flag-everything baseline | 0.2200 | 1.0000 | 0.3607 | 1.0000 | — | — |
| SatyaCheck (uncalibrated) | **0.6957** | 0.4848 | **0.5714** | **0.0598** | 0.1360 | 6045.99 |
| SatyaCheck (calibrated, 250 dev) | **0.6957** | 0.4848 | **0.5714** | **0.0598** | **0.1341** | 6108.33 |

## Dev Diagnosis & Final Logic on Unused Source-Disjoint RAGTruth Rows (`ml/eval/final_unused_eval.json`)

### Dev-Split Check-by-Check False-Positive Diagnosis (`n=200`, `split == "train"`)
- False flags on faithful dev rows: `nli_contradiction: 67`, `self_contradiction: 64`, `rule_number_mismatch: 15`, `rule_unverified_number: 5`, `span_detector: 1`.
- **A (Detector only):** `P=0.9833`, `R=0.8676`, `F1=0.9219`, `FPR=0.0076`
- **B (Detector + number mismatch):** `P=0.7973`, `R=0.8676`, `F1=0.8310`, `FPR=0.1136`
- **C (Detector + all contradiction overrides):** `P=0.4923`, `R=0.9412`, `F1=0.6465`, `FPR=0.5000`
- **Decision:** Selected **A** (`LettuceDetect` + `citation_fabricated`) for the response-level `verdict` when `SpanDetector` is loaded, keeping `rule_number_mismatch`, `nli_contradiction`, and `self_contradiction` as warnings/explanations in `claims[]` / `flagged_spans[]`.

### Final Unused Source-Disjoint Test Evaluation (`n=150`, `skip_first=920`, `25` unique `source_id`s, `pos_rate=0.64`)
- **Precision:** `0.9062` (`TP=87`, `FP=9`)
- **Recall:** `0.9062` (`FN=9`)
- **F1:** `0.9062`
- **False-Positive Rate:** `0.1667` (`TN=45`)
- **Latency:** `p50 = 5515.31 ms`, `p95 = 12776.67 ms` *(note: p95 exceeds 10s on long multi-paragraph RAGTruth documents; on `satya_tools/sample_cases.jsonl` in Docker, `p95 = 0.97s`)*

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
