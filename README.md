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

> **About `models/`:** If the zip already includes the `models/` folder (`models/manifest.json`), **no internet connection is needed**—skip straight to Option A or Option B.
> If `models/` is not included, run the one-time download step while online (see *Downloading Models* below).

---

### Option A: Run with Docker Compose (Recommended)

**Prerequisite:** Docker Desktop (or Docker Engine + Compose) must be running.

```bash
docker compose up --build
```

Once started:
- **Web Dashboard (Docker Nginx):** http://localhost:5173
- **Unified App & Backend API:** http://localhost:8000 (Swagger docs: http://localhost:8000/docs)
- **Health Check:** http://localhost:8000/api/v1/health

To stop:
```bash
docker compose down
```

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
   Expected: `22 passed`.

---

## Hardware & Model Notes
- **Models used:**
  - Embeddings: `BAAI/bge-small-en-v1.5` (MIT)
  - Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0)
  - NLI Contradiction: `cross-encoder/nli-deberta-v3-base` (Apache-2.0)
  - Unsupported Spans: `KRLabsOrg/lettucedect-base-modernbert-en-v1` (MIT)
  - Optional Generator (P7): `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, Apache-2.0; falls back to deterministic extractive citation synthesis if not downloaded)
- **macOS Docker note:** Docker Desktop on macOS runs Linux containers on CPU without Apple GPU passthrough. `/api/v1/verify` is fast on CPU; for GPU-accelerated P7 generation, run the backend natively (Option B).
- **Tested Input Lengths & Latency Budget:** Verified on `1,780` RAGTruth responses up to **`2,024` response chars** and **`5,533` context chars** (`p50 = 2.43s`, `p95 = 5.39s` on CPU). Requests enforce a `7.5s` verification budget (`max_verify_seconds: 7.5`, `max_nli_pairs: 24`) and return a partial result marked `HUMAN_REVIEW` if exceeded; hard API input cap is `50,000` chars.

## API Endpoints
- `GET /api/v1/health` — system & loaded model status
- `POST /api/v1/verify` — verify an AI response (`response_text`, optional `source_context`)
- `POST /api/v1/ask` & `POST /api/v1/ask/stream` — Q&A over uploaded documents and CSV/SQLite tables
- `POST /api/v1/sources`, `GET /api/v1/sources`, `DELETE /api/v1/sources/{id}` — workspace-isolated document management
- `GET /api/v1/reports/{id}`, `GET /api/v1/reports/{id}/passport` — audit report & Evidence Passport export
- `GET /api/v1/reviews`, `POST /api/v1/reviews/{id}` — human review queue
- `POST /api/v1/stress-test`, `GET /api/v1/conflicts`, `POST /api/v1/lms/gate`, `GET /api/v1/knowledge-gaps`
