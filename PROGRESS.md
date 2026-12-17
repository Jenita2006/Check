# SatyaCheck — Build Progress

## Environment & Hardware Detected
- **OS**: macOS (Darwin 27.2.0, arm64)
- **Chip**: Apple M5
- **RAM**: 16 GB
- **Docker**: Docker version 29.3.1 (installed)
- **Selected Generator Model Size**: Qwen3.5 4B GGUF Q4_K_M (`unsloth/Qwen3.5-4B-GGUF`) via `llama-cpp-python` (selected 4B for 16 GB RAM; configurable via `LLM_MODEL_PATH`). Note: Docker on macOS runs Linux containers on CPU without Apple GPU passthrough, so `/verify` is optimized for CPU (ONNX int8 / batched inference), while native macOS execution can use Metal for P7 generation if needed.

## PDF vs. MASTER_PROMPT.md Discrepancies
1. **Verdict enum vs. `unverifiable`**:
   - PDF p. 2 lists: `trustworthy, partially reliable, misleading, fabricated, or unverifiable`.
   - PDF p. 3 Required API Contract lists: `"verdict": "trustworthy|partially_reliable|misleading|fabricated"`.
   - **Resolution** (per MASTER_PROMPT.md §8): Return `"verdict": "partially_reliable"` to satisfy the strict API contract enum, alongside `"verifiability": "unverifiable"` and `"recommendation": "HUMAN_REVIEW"`.
2. **Stage 3 model wording**:
   - PDF p. 4 Stage 3 says "using only proprietary/self-built models", whereas PDF p. 2 Tech Stack says "Any programming language / any model — the only hard restriction is no paid third-party APIs".
   - **Resolution**: Use local open-weights models (`bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2`, `nli-deberta-v3-base`, `lettucedect-base-modernbert-en-v1`, `Qwen3.5-4B-Q4_K_M.gguf`) plus our fine-tuned span detector and calibrated logistic regression scorer, with zero external APIs and zero runtime network calls.
3. **Organiser datasets & evaluation harness**:
   - PDF p. 3–4 references organiser-provided datasets and evaluation harness. Neither is present in `reference/`.
   - **Resolution**: Build dataset/harness loaders in `ml/` so official files can be dropped in later; use small hand-written test cases for verification and never report them as benchmark results.

## Phase Plan
- [x] **Phase 0**: Read PDF & `reference/local-ai-qa-mvp-main/`, detect hardware, initialize Git.
- [x] **Phase 1**: Skeleton, health, verify schema, Docker, offline model download script.
  - Built: FastAPI app (`backend/app/main.py`, `api/routes.py`), Pydantic v2 schemas (`schemas/health.py`, `schemas/verify.py`), SQLite schema (`core/db.py`), structured JSON logging (`core/logging.py`), `Dockerfile`, `docker-compose.yml`, `scripts/download_models.py`, pinned `backend/requirements.txt`.
  - Tests: `backend/tests/test_phase1_contract.py` — 3 passed in 0.55s; `docker compose config -q` passed.
- [x] **Phase 2**: MVP (Stage 2): ingestion, claims, evidence, NLI and rules, flagged spans, score, simple UI.
  - Built: `core/thresholds.yaml` + `thresholds.py`, `services/ingest/{chunker,loaders,service}.py` (token chunking ~200/40 overlap, workspace isolation, filename sanitization, SHA-256 dedup, delete), `services/retrieval/{models,hybrid}.py` (FAISS + BM25 + RRF + CrossEncoder reranker + LRU cache), `services/verify/{claims,rules,nli,explanations,service}.py`, `services/scoring/scorer.py`, `POST/GET/DELETE /api/v1/sources`, and React+Vite+TS UI (`frontend/`).
  - Tests: `pytest backend/tests/ -v` — 9 passed in 1.17s (including all 4 defect regressions); `frontend/` `tsc -b && vite build` passed.
- [x] **Phase 3**: Span detector, citation and self-contradiction checks, evaluation script.
  - Built: `services/verify/spans.py` (ModernBERT token-level span detector), `services/verify/self_contradiction.py` (intra-response rule + NLI contradiction check), `services/verify/citations.py` (offline URL/DOI/Author-Year check with positive-proof fabrication rule), `ml/data/loaders.py`, `ml/eval/run.py` (precision/recall/F1/FPR/p50/p95 + ablations).
  - Tests: `pytest backend/tests/ -v` — 12 passed in 1.18s; `ml/eval/run.py` ran on 6 hand-written sanity cases with `bge-small-en-v1.5` + `ms-marco-MiniLM-L6-v2` (p50=123.36ms, p95=507.47ms). (`nli-deberta-v3-base` and `lettucedect-base-modernbert-en-v1` still downloading in background).
- [x] **Phase 4**: Document Q&A.
  - Built: `schemas/ask.py`, `services/qa/generator.py` (`AnswerGenerator` interface, `LlamaCppGenerator` for Qwen3.5 4B GGUF Q4, `ExtractiveFallbackGenerator`), `services/qa/service.py` (hybrid search + rerank, abstention + `knowledge_gaps` logging, SSE streaming draft -> verification), `POST /api/v1/ask`, `POST /api/v1/ask/stream`.
  - Tests: `pytest backend/tests/ -v` — 15 passed in 1.30s (ran by user).
- [x] **Phase 5**: Fine-tuning and calibration.
  - Built: `ml/train/synthetic_perturbations.py` (doc-level split), `ml/train/train_span_detector.ipynb` (GPU notebook template), `ml/train/calibrate_scorer.py`, `backend/app/services/scoring/calibrator.py`, `backend/tests/test_phase5_ml.py`.
  - Status: Fine-tuning on GPU notebook is **NOT DONE** locally (base `KRLabsOrg/lettucedect-base-modernbert-en-v1` remains active).
- [x] **Phase 6**: Dashboard and review queue.
  - Built: `schemas/reviews.py`, `services/report/service.py`, `GET /api/v1/reports/{id}`, `GET /api/v1/reviews`, `POST /api/v1/reviews/{id}`, auto-enqueue on non-ACCEPT, `backend/tests/test_phase6_reviews.py`, and upgraded `frontend/src/App.tsx` with Ask, Verify + Evidence Split-View, Review Queue, and Sources tabs.
- [x] **Phase 7**: SQL Q&A.
  - Built: `services/sql/service.py` (CSV -> per-workspace SQLite `tabular.db`, `sqlglot` single-`SELECT` validation, read-only `mode=ro` execution, template rendering, low-confidence -> `HUMAN_REVIEW`), wired into `IngestionService` & `QAService`, `backend/tests/test_phase7_sql.py`.
- [x] **Phase 8**: Distinctive features.
  - Built: `services/report/distinctive.py` + endpoints `GET /api/v1/reports/{id}/passport`, `POST /api/v1/stress-test`, `GET /api/v1/conflicts`, `POST /api/v1/lms/gate`, `GET /api/v1/knowledge-gaps`, `backend/tests/test_phase8_distinctive.py`.
- [x] **Phase 9**: Submission pack.
  - Built: `README.md`, `openapi.yaml`, `docs/{architecture.png,model_card.md,evaluation_report.md,summary.md,demo_script.md}`, `frontend/Dockerfile`, updated `docker-compose.yml`, `scripts/generate_submission_assets.py`.
  - Verification results:
    - `pytest backend/tests/ -v`: **22 passed in 2.76s** (Phases 1–8).
    - `scripts/generate_submission_assets.py`: generated `openapi.yaml` and `docs/architecture.png`.
    - `ml/eval/run.py --output ml/eval/sanity_eval.json`: ran with all 4 core models loaded (`embeddings`, `reranker`, `nli`, `span_detector`); `p50_latency_ms=76.9`, `p95_latency_ms=2473.24` on 6 hand-written sanity cases.
    - `frontend`: `tsc -b && vite build` succeeded in 174ms.
    - `docker compose up --build -d`: **NOT TESTED** because Docker Desktop daemon is not running (`unix:///Users/mounish/.docker/run/docker.sock` not found).

## Current Status
All 9 phases implemented and 22/22 backend tests + frontend build + eval script passed. Remaining manual checks: start Docker Desktop and run `docker compose up --build -d`, and optionally run `ml/train/train_span_detector.ipynb` on a GPU notebook when organiser datasets arrive.
