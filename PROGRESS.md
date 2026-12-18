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
- [x] **Phase 9**: Submission pack & End-to-End Verification.
  - Built: `README.md`, `openapi.yaml`, `docs/{architecture.png,model_card.md,evaluation_report.md,summary.md,demo_script.md}`, `frontend/Dockerfile`, updated `docker-compose.yml`, `scripts/generate_submission_assets.py`.
  - Verification results:
    - `pytest backend/tests/ -v`: **22 passed** (Phases 1–8).
    - `docker compose up --build -d`: Both `satyacheck-backend` (`0.0.0.0:8000->8000/tcp`) and `satyacheck-frontend` (`0.0.0.0:5173->80/tcp`) running; `/api/v1/health` shows all 5 models loaded (`embeddings`, `reranker`, `nli`, `span_detector`, `generator`), `offline_mode: true`.
    - Full `/api/v1/ask` end-to-end inside Docker: `ask_total_time_s = 4.186s` (`verify_latency_ms = 1228.13ms`, `verdict = "trustworthy"`, `reliability_score = 0.8453`).
    - Fresh clone (`git clone`) + `docker run --network none`: `OFFLINE_HEALTH` passed (`models_loaded` all `true`), `/api/v1/verify` flagged `"3 students"` (`verdict = "misleading"`, `score = 0.0012`, `latency_ms = 804.97`).
    - Sanity `fpr = 0.5` root cause: `lettucedect-base-modernbert-en-v1` flagged `'Python 3.11'` (score `0.8759`) verbatim from evidence; added non-numeric verbatim-in-evidence guard in `VerificationService` (keeping numeric entity/unit binding strict, tested by `test_numeric_entity_unit_binding_60_computers`).
    - 4-way RAGTruth dev ablation (`ml/eval/ablation_ragtruth_dev.py`, 200 `train` rows): **A (LettuceDetect alone)** `P=0.9839, R=0.8971, F1=0.9385, FPR=0.0076`; **B (A+number)** `F1=0.8493, FPR=0.1212`; **C (A+B+NLI)** `F1=0.8435, FPR=0.1288`; **D (old full)** `F1=0.5113, FPR=0.9848`.
    - Integrated `lettucedetect==0.3.0` (`HallucinationDetector`) as the verdict driver, disabled NLI `neutral` self-flagging and heuristic negation when NLI is loaded, and kept other checks for explanations.
    - Dev check diagnosis (`ml/eval/diagnose_contradiction_dev.py`, `n=200`): `nli_contradiction=67`, `self_contradiction=64`, `rule_number_mismatch=15`, `rule_unverified_number=5`, `span_detector=1`. Detector-only **A** (`F1=0.9219, FPR=0.0076`) beat **B** (`F1=0.8310, FPR=0.1136`) and **C** (`F1=0.6465, FPR=0.5000`); aligned verdict with **A** while keeping other checks as warnings/explanations.
    - Pooled unused RAGTruth test (`ml/eval/ragtruth_all_unused_report.json`, `n=1780` after `offset=920`): Overall **`P=0.7643 [0.7337, 0.7924]`**, **`R=0.8444 [0.8162, 0.8689]`**, **`F1=0.8024 [0.7783, 0.8235]`**, **`FPR=0.1793 [0.1573, 0.2036]`**, `p50=2425.44ms`, **`p95=5388.04ms`** (`Data2txt n=880`: `F1=0.8769, FPR=0.2166, p95=6290.69ms`; `QA n=900`: `F1=0.5915, FPR=0.1635, p95=2962.02ms`; `3` rows hit `7.5s` budget -> `HUMAN_REVIEW`).

## Current Status
All 7 Finish Prompt tasks executed:
- Task 1: Profiled 4,340-char request inside Docker (`load=3.36s`, `retrieval_rerank=2.95s`, `nli=4.92s`, `span_detector=2.88s`), added `CorpusIndex` caching + `OMP_NUM_THREADS=4` + model warmup + `7.5s` wall-clock budget with `unfinished_checks` + `HUMAN_REVIEW`; re-timed 100 longest unused RAGTruth rows in Docker (`4,602–7,255` chars): `p50=8.478s`, `p95=9.363s`, `max=10.811s`, `budget_hits=99`.
- Task 2: Documented `scripts/download_models.py` + model sizes/licenses in `README.md`.
- Task 3: Added `ml/data/organiser/README.md` + `backend/tests/test_organiser_loader.py` (`26 passed in 3.81s`).
- Task 4: Updated `README.md`, `docs/{model_card.md,evaluation_report.md,summary.md,demo_script.md}`, regenerated `openapi.yaml` + `docs/architecture.png`, and added `backend/tests/test_openapi_sync.py`.
- Task 5: Added Nginx `/api/` proxy (`frontend/nginx.conf`); headless browser UI test `NOT TESTED` (Chrome DevTools `DevToolsActivePort` missing, Playwright not installed).
- Task 6: Added MIT `LICENSE`, verified `.gitignore` exclusions and zero secrets in working tree or git history.
- Hard 10s wall-clock limit fix: Lowered `max_verify_seconds` to `6.0`, switched NLI mini-batching to size `2` with `deadline - 0.5` cutoff, and replaced `with ThreadPoolExecutor` in `service.py` with `pool.shutdown(wait=False, cancel_futures=True)`. Re-ran 26 backend tests (`26 passed in 2.61s`), 3 safety checks (all `REJECT`/`misleading`), and 100 longest RAGTruth `test` rows in Docker: `p50=6.256s`, `p95=8.263s`, `max=9.200s`, `all_under_10s=true`, `100/100` returned partial `HUMAN_REVIEW` results with `unfinished_checks` (`span_detector`: 41, `nli,span_detector`: 55, `nli,self_contradiction,span_detector`: 3, `retrieval,nli,self_contradiction,span_detector`: 1).
- Empty-folder model download proof: Cloned to `/tmp/satyacheck-dl-test` (no `models/`), followed `README.md` (`scripts/download_models.py --include-llm`: `1547.45s`, `5.0G` total across `BAAI__bge-small-en-v1.5` `269M`, `cross-encoder__ms-marco-MiniLM-L6-v2` `205M`, `cross-encoder__nli-deberta-v3-base` `1.4G`, `KRLabsOrg__lettucedect-base-modernbert-en-v1` `586M`, `llm` `2.6G`), started `docker compose up -d`, verified `/api/v1/health` (all 5 models loaded), `/api/v1/verify` (3 safety checks all `misleading`/`REJECT`), and `/api/v1/sources` + `/api/v1/ask` (`verdict=trustworthy`, `recommendation=ACCEPT`, `reliability_score=0.8334`, `latency_ms=224.79`). Cleaned up `/tmp/satyacheck-dl-test` and restored main `docker compose up -d`.
- Calibrator tracked + manifest: Updated `.gitignore` to track `models/calibrator.joblib` (`2,628` bytes, `sha256: 126602916b153afb31f7df489e03239ee9d4bd023466e8ff61c33c397a3d27d3`), recorded `250` RAGTruth train IDs + library versions in `ml/train/calibrator_manifest.json`, and proved clean clone reports `"calibrated"` with bit-for-bit identical verification scores.
- One-command demo + gated share link + Playwright E2E + HANDOFF: Added `scripts/demo_start.sh` (`DEMO STATUS: PASS`), `scripts/share.sh` + Nginx HTTP Basic Auth + `client_max_body_size 25m` (`401` unauth, `200` auth, `413` >25MB), `scripts/test_dashboard_playwright.py` (`6/6 PASS`, screenshots in `docs/`), and `HANDOFF.md`.
- Final empty-folder check (`/tmp/satyacheck-final-check` on commit `25af033`): Followed `README.md`, downloaded `5.0G` models in `2195.95s`, ran `26 passed in 2.01s`, `./scripts/demo_start.sh --build` (`DEMO STATUS: PASS`, `calibration_status=calibrated`, 3 safety checks `REJECT`), Playwright E2E (`6/6 PASS`), `./scripts/share.sh --test-gate-only` (`unauth=401, auth=200` + 26MB `413`), 100 longest RAGTruth rows (`p50=6.332s, p95=8.409s, max=9.691s, all_under_10s=true, partial_results=100/100`), secret scan clean (`CLEAN_TRACKED_SECRETS`, `CLEAN_HISTORY_SECRETS`), `.git`=`1.6M`, clean checkout=`2.7M`.
- Tabular PDF QA abstention & calibrated-flag fix (`qa/service.py`): Fixed false abstention on tabular PDFs like `Marksheets_.pdf` (`rerank_score=0.1429 < 0.15` despite `dense_cos=0.6632` and `0.67` keyword overlap) by adding whole-word + dense-similarity fallback in `QAService._has_sufficient_evidence` (leaving `/verify` logic and `thresholds.yaml` untouched) and fixing `calibrated` on abstention responses (`calibrated = calibrator is not None`). Added `test_ask_tabular_keyword_fallback_when_rerank_score_low` (`27 passed in 2.45s`).
