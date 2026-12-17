# SatyaCheck — Offline AI Hallucination Detection & Local Q&A

SatyaCheck is a fully offline platform combining:
- **P2 (Hallucination Detection & Reliability Scoring):** Verifies any AI-generated response (or LMS response) against provided context or a local knowledge base, flagging contradictions, unsupported spans, rule mismatches, and unverified/fabricated citations.
- **P7 (Local Document & Database Q&A):** Answers natural-language questions from local PDF, TXT, DOCX, CSV, and SQLite sources without external APIs, passing every answer through the shared Verification Engine before returning a score.

## Hardware & Model Configuration
- **Detected Host:** macOS (arm64, Apple M5, 16 GB RAM), Docker 29.3.1
- **Models (all open-weights, local-only at runtime):**
  - Embeddings: `BAAI/bge-small-en-v1.5` (MIT)
  - Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0)
  - Contradiction (NLI): `cross-encoder/nli-deberta-v3-base` (Apache-2.0)
  - Unsupported Spans: `KRLabsOrg/lettucedect-base-modernbert-en-v1` (MIT)
  - Generator (P7 only, 16 GB RAM): `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`) via `llama-cpp-python` (with deterministic extractive fallback when no GGUF is present)

> **macOS Docker note:** Docker Desktop on macOS runs Linux containers on CPU without Apple GPU passthrough. `/api/v1/verify` is optimized for CPU; for GPU-accelerated P7 answer generation, run the backend natively on macOS.

## Setup & Run

### 1. Download Models (once, while online)
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r backend/requirements.txt
.venv/bin/python scripts/download_models.py
# Optional (for local LLM generation in P7):
.venv/bin/python scripts/download_models.py --include-llm --llm-size 4b
```

### 2. Run with Docker Compose (offline after build)
```bash
docker compose up --build
```
- Backend API: `http://localhost:8000` (Swagger: `http://localhost:8000/docs`)
- Frontend Dashboard: `http://localhost:5173`

### 3. Run Natively (Dev & Tests)
```bash
# Backend
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

# Frontend
cd frontend && npm install && npm run dev

# Tests
PYTHONPATH=backend .venv/bin/pytest backend/tests/ -v
```

## API Endpoints
- `GET /api/v1/health`
- `POST /api/v1/verify`
- `POST /api/v1/ask` & `POST /api/v1/ask/stream`
- `POST /api/v1/sources`, `GET /api/v1/sources`, `DELETE /api/v1/sources/{id}`
- `GET /api/v1/reports/{id}`, `GET /api/v1/reports/{id}/passport`
- `GET /api/v1/reviews`, `POST /api/v1/reviews/{id}`
- `POST /api/v1/stress-test`, `GET /api/v1/conflicts`, `POST /api/v1/lms/gate`, `GET /api/v1/knowledge-gaps`
