# SatyaCheck — Offline AI Hallucination Detection & Local Q&A

SatyaCheck is a 100% offline platform combining:
- **Hallucination Detection & Reliability Scoring (P2):** Verifies any AI-generated response against provided context or a local knowledge base, flagging contradictions, unsupported spans, number/date/negation rule mismatches, and unverified or fabricated citations.
- **Local Document & Database Q&A (P7):** Answers natural-language questions from local PDF, TXT, DOCX, CSV, and SQLite sources without external APIs, passing every answer through the shared Verification Engine before returning a score.

---

## Quick Start (After Unzipping)

Unzip the archive and enter the project folder:
```bash
unzip satyacheck.zip
cd satyacheck
```

> **About `models/`:** If the archive already includes the `models/` folder (`models/manifest.json`), **no internet connection is needed**—skip straight to Option A or Option B.
> If `models/` is missing (e.g. a fresh `git clone`), download the pinned models once while online before starting:
> ```bash
> python3 -m venv .venv && .venv/bin/pip install huggingface-hub
> .venv/bin/python scripts/download_models.py --include-llm
> ```
> (Omit `--include-llm` to download only the 4 verification models `~1.6 GB` instead of also downloading `Qwen3.5-4B-Q4_K_M.gguf` `~2.74 GB`.)

---

### Option A: One-Command Demo with Docker Compose (Recommended)

**Prerequisite:** Docker Desktop (or Docker Engine + Compose) must be running.

Start everything, warm up `/verify` and `/ask`, run the three safety checks, and print the URL + `PASS`/`FAIL`:
```bash
./scripts/demo_start.sh
```
(Pass `./scripts/demo_start.sh --build` after pulling code changes, or run `docker compose up --build` directly.)

Once started:
- **Web Dashboard (Docker Nginx):** http://localhost:5173
- **Unified App & Backend API:** http://localhost:8000 (Swagger docs: http://localhost:8000/docs)
- **Health Check:** http://localhost:8000/api/v1/health

To stop:
```bash
docker compose down
```

#### Temporary Password-Gated Share Link (`cloudflared`)
To share the running dashboard temporarily with a remote reviewer, set a strong password in `SHARE_PASSWORD` (never commit passwords to Git) and run:
```bash
SHARE_USER=satyacheck SHARE_PASSWORD='replace-with-strong-password' ./scripts/share.sh
```
This enables Nginx HTTP Basic Auth and a `25 MB` upload size limit (`client_max_body_size 25m`) in front of the frontend and opens a Cloudflare quick tunnel (`https://*.trycloudflare.com`).
> **Important:** The share link works **only while `scripts/share.sh` is running**. Press `Ctrl+C` as soon as you finish to close the tunnel and remove external access.

---

### Option B: Run Natively (Without Docker)

**Prerequisites:** Python 3.11+ (or [`uv`](https://docs.astral.sh/uv/)), Node.js 18+, and `npm`.

#### 1. Set up Python environment & install backend dependencies
Using `uv` (recommended):
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 || uv pip install --python .venv/bin/python torch==2.15.0
uv pip install --python .venv/bin/python -r backend/requirements.txt
uv pip install --python .venv/bin/python --no-deps "lettucedetect @ git+https://github.com/KRLabsOrg/LettuceDetect.git@af01c274172b18125b788df22d925c570cb99777"
```
Or using standard `venv` + `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 || pip install torch==2.15.0
pip install -r backend/requirements.txt
pip install --no-deps "lettucedetect @ git+https://github.com/KRLabsOrg/LettuceDetect.git@af01c274172b18125b788df22d925c570cb99777"
```

#### 2. (Only if `models/` is missing) Download local models once while online
```bash
.venv/bin/python scripts/download_models.py
# Optional (for local LLM generation in Q&A, ~2.7 GB):
.venv/bin/python scripts/download_models.py --include-llm --llm-size 4b
```
*(After this completes, runtime execution is 100% offline with `HF_HUB_OFFLINE=1`.)*

#### 3. Start the Backend (Terminal 1)
macOS / Linux:
```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Windows PowerShell:
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

#### 4. Start the Frontend Dashboard (Terminal 2)
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173** in your browser.

---

## Quick Verification Check

1. **In the UI (http://127.0.0.1:5173):**
   - Go to **Verify & Evidence**, enter `"There are 3 students."` with source context `"Semester 3. Total students: 60."`, and click **Verify Response**.
   - It flags `CONTRADICTED` with `suggested_correction: "60"` and `reliability_score <= 0.35`.
2. **Run the automated test suite:**
   ```bash
   PYTHONPATH=backend .venv/bin/pytest backend/tests/ -v
   ```
   Expected: `26 passed`.

---

## Hardware, Models & Tested Limits
- **Docker Container Limits Tested:** `10` CPUs, `7.653 GiB` RAM (`6.061 GiB` used with all 5 models loaded).
- **Models (downloaded by `scripts/download_models.py` with pinned revisions in `models/manifest.json`; measured `du -sh` sizes = `5.0 GB` total in `1,547.45 s`):**
  - Embeddings: `BAAI/bge-small-en-v1.5` (MIT, `269 MB` on disk)
  - Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, `205 MB` on disk)
  - NLI Contradiction: `cross-encoder/nli-deberta-v3-base` (Apache-2.0, `1.4 GB` on disk)
  - Unsupported Spans: `KRLabsOrg/lettucedect-base-modernbert-en-v1` (MIT, `586 MB` on disk)
  - Optional Generator (P7): `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, Apache-2.0, `2.6 GB` on disk; falls back to deterministic extractive citation synthesis if not downloaded)
- **macOS Docker note:** Docker Desktop on macOS runs Linux containers on CPU without Apple GPU passthrough. `/api/v1/verify` runs on CPU; for GPU-accelerated P7 generation, run the backend natively (Option B).
- **Tested Input Lengths & Latency Budget:**
  - Across `1,780` unused RAGTruth `test` rows (`response_chars` up to `2,024`, `context_chars` up to `5,533`), `/verify` achieved `F1 = 0.8024`, `FPR = 0.1793`, `p50 = 2.43s`, `p95 = 5.39s` (and `QA` precision `0.4937`).
  - Inside Docker on the `100` longest RAGTruth `test` rows (`4,602–7,255` total chars) with `max_verify_seconds: 6.0` and non-blocking thread shutdown, `p50 = 6.256s`, `p95 = 8.263s`, `max = 9.200s` (`all_under_10s = true`; all `100/100` returned partial `HUMAN_REVIEW` results with `unfinished_checks`).
  - **Supported full-verification length:** up to `~2,000` response chars / `~3,500` context chars (`p95 < 6s` on CPU); longer inputs (up to `50,000` chars) are capped by the `6.0s` wall-clock budget (returning a partial `HUMAN_REVIEW` result under `10s` if exceeded).

## API Endpoints
- `GET /api/v1/health` — system & loaded model status
- `POST /api/v1/verify` — verify an AI response (`response_text`, optional `source_context`)
- `POST /api/v1/ask` & `POST /api/v1/ask/stream` — Q&A over uploaded documents and CSV/SQLite tables
- `POST /api/v1/sources`, `GET /api/v1/sources`, `DELETE /api/v1/sources/{id}` — workspace-isolated document management
- `GET /api/v1/reports/{id}`, `GET /api/v1/reports/{id}/passport` — audit report & Evidence Passport export
- `GET /api/v1/reviews`, `POST /api/v1/reviews/{id}` — human review queue
- `POST /api/v1/stress-test`, `GET /api/v1/conflicts`, `POST /api/v1/lms/gate`, `GET /api/v1/knowledge-gaps`
# Check
