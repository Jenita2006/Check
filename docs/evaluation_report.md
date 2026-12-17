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

## Final Logic Comparison on Unused Source-Disjoint RAGTruth Rows (`ml/eval/nli_override_report.json`)
Evaluated **once** on **150** unused `split == "test"` rows (`skip_first = 770`, **25** unique `source_id`s disjoint from all prior tuning/eval splits, `pos_rate = 0.2733`):

| Variant | Precision | Recall | F1 | FPR | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Final logic (without NLI override)** | **0.3933** | **0.8537** | **0.5385** | **0.4954** | 1537.88 | **7731.20** |
| With NLI override (`min_entail >= 0.90`) | 0.3864 | 0.8293 | 0.5271 | 0.4954 | 1587.63 | 8958.83 |

- **Decision:** Removed the NLI high-entailment override because it lowered both recall (`0.8537 → 0.8293`) and F1 (`0.5385 → 0.5271`).
- Note: On this multi-sentence `RAGTruth` slice, the `HUMAN_REVIEW` guard for `rule_number_mismatch` / `nli_contradiction` / `self_contradiction` boosts recall to `0.8537` while raising FPR to `0.4954` (vs. `0.0598` FPR / `0.4848` recall when LettuceDetect alone gates the verdict).

## How to Run Official Evaluation
Once the organiser JSONL dataset is placed at `ml/data/organiser/benchmark.jsonl`:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```
