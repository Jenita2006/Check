# SatyaCheck Model & Technique Card

## Approach
SatyaCheck uses a multi-stage, deterministic + neural verification pipeline rather than LLM-as-a-judge:
1. **Claim Decomposition & Typing:** Splits responses into atomic claims with exact character offsets and classifies each as `factual`, `inference`, `opinion`, or `assumption`.
2. **Hybrid Retrieval & Reranking:** Combines `BAAI/bge-small-en-v1.5` (FAISS `IndexFlatIP`) and `BM25Okapi` via Reciprocal Rank Fusion (RRF), then reranks with `cross-encoder/ms-marco-MiniLM-L6-v2` (top 3 per claim).
3. **Independent Verification Checks:**
   - **NLI:** `cross-encoder/nli-deberta-v3-base` (batched `(evidence, claim)` pairs).
   - **Span Detector:** `KRLabsOrg/lettucedect-base-modernbert-en-v1` (token-level unsupported span detection).
   - **Deterministic Rules:** Clause-scoped number-entity-unit binding, year/date consistency, negation polarity.
   - **Self-Contradiction:** Intra-response rule + NLI comparison across related claims.
   - **Citation Verification:** Local registry matching for URLs, DOIs, and `(Author, Year)` citations.
4. **Scoring & Calibration:** Combines claim status shares, max contradiction probability, span coverage, rule/citation failure rates, and retrieval quality. Includes a sigmoid-calibrated `LogisticRegression` pipeline (`ml/train/calibrate_scorer.py`); labeled `"uncalibrated"` in the UI until calibrated on a dev split.

## Models & Licenses
| Role | Model | License |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | MIT |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` | Apache-2.0 |
| NLI | `cross-encoder/nli-deberta-v3-base` | Apache-2.0 |
| Span Detector | `KRLabsOrg/lettucedect-base-modernbert-en-v1` | MIT |
| Generator (P7) | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) | Apache-2.0 |

## Training & Calibration Status
- **Span Detector Fine-Tuning:** `NOT DONE` locally (GPU notebook provided in `ml/train/train_span_detector.ipynb` with `ml/train/synthetic_perturbations.py` doc-level splitting). Base `KRLabsOrg/lettucedect-base-modernbert-en-v1` (`lettucedetect==0.3.0`) is active as the primary verdict driver, with confirmed `rule_number_mismatch`, `nli_contradiction`, and `self_contradiction` routing to `HUMAN_REVIEW` (never `ACCEPT`).
- **Calibrator:** Trained on 250 `RAGTruth` `split == "train"` dev responses (`models/calibrator.joblib`, `CalibratedClassifierCV(LogisticRegression)`), reducing held-out Brier score to `0.1341`.
- **NLI High-Entailment Override:** Tested on 150 unused source-disjoint `RAGTruth` test rows (`25` unique sources) and **removed** because it reduced recall (`0.8537 → 0.8293`) and F1 (`0.5385 → 0.5271`) without improving FPR (`0.4954`).

## Known Limitations
- **Organiser benchmark & harness:** Official organiser datasets and evaluation harness have not been received in `reference/`.
- **Task-type variance (on 1,780 unused RAGTruth test rows):** `QA` precision is `0.4937` (`95% CI [0.4309, 0.5567]`) vs `Data2txt` `0.8792`, while `Data2txt` FPR is `0.2166` (`95% CI [0.1746, 0.2654]`) vs `QA` `0.1635`; `Summary` rows were not present in the `offset > 920` unused test slice.
- **Fine-tuning & ONNX int8:** ModernBERT span detector fine-tuning (`ml/train/train_span_detector.ipynb`) is `NOT DONE` locally (base `lettucedect-base-modernbert-en-v1` is active), and NLI (`nli-deberta-v3-base`) runs on PyTorch CPU rather than ONNX int8.
- **Time-budgeted partial verification:** Responses exceeding `max_verify_seconds: 6.0` (`7.5` during the earlier `1,780`-row run) or `max_nli_pairs: 24` stop early and route remaining claims to `HUMAN_REVIEW` (`3 / 1,780` rows hit the budget).
- **SQL Q&A:** Deterministic schema-matched templates handle common aggregations/filters and route low-confidence queries to `HUMAN_REVIEW`.

## Resource Footprint & Tested Docker Latency
- **Docker Container Limits:** `10` CPUs, `7.653 GiB` RAM (`6.061 GiB` used with all 5 models loaded).
- **Verification models:** ~1.6 GB on disk (`bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2`, `nli-deberta-v3-base`, `lettucedect-base-modernbert-en-v1`).
- **Optional Qwen3.5 4B `Q4_K_M` GGUF:** ~2.74 GB on disk.
- **Latency:** On `1,780` unused RAGTruth test rows (`<= 2,024` response chars, `<= 5,533` context chars), `p50 = 2.43s`, `p95 = 5.39s`. Inside Docker on the `100` longest RAGTruth `test` rows (`4,602–7,255` total chars) with `max_verify_seconds: 6.0`, `p50 = 6.256s`, `p95 = 8.263s`, `max = 9.200s` (`all_under_10s = true`; `100/100` returned partial `HUMAN_REVIEW` results with `unfinished_checks`).
