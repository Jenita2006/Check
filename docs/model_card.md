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
- Organiser benchmark datasets and official evaluation harness have not been provided yet.
- Clause-level number binding handles standard prose and `Key: Value` patterns; complex multi-clause coreference relies on NLI.
- Text-to-SQL uses deterministic schema-matched templates for common aggregations/filters and routes low-confidence queries to `HUMAN_REVIEW`.

## Resource Footprint
- 4 verification/retrieval models total ~1.6 GB on disk; runs on CPU in <10s per `/verify` request.
- Optional Qwen3.5 4B `Q4_K_M` GGUF is ~2.7 GB (fits within 16 GB RAM).
