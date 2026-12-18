# SatyaCheck — Manager Handoff Guide

> **Prototype Status Notice:** SatyaCheck is a **hackathon / evaluation prototype**, not a production-ready system. It has no multi-user production authentication, relies on a base (non-fine-tuned) span detector, and requires human review on partial or low-confidence checks.

---

## 1. What SatyaCheck Does

SatyaCheck is a 100% offline-capable platform combining two capabilities behind a single verification engine:

1. **AI Hallucination Detection (P2):** Takes any AI-generated answer (along with optional source passages or your uploaded local documents) and checks each factual claim for:
   - Unsupported spans (`KRLabsOrg/lettucedect-base-modernbert-en-v1`)
   - Contradictions (`cross-encoder/nli-deberta-v3-base`)
   - Numeric/entity/unit mismatches, negation flips, self-contradictions, and unverified/fabricated citations
   - Produces a **Reliability Score**, **Verdict** (`trustworthy`, `partially_reliable`, `misleading`, or `fabricated`), **Recommendation** (`ACCEPT`, `HUMAN_REVIEW`, or `REJECT`), plain-English reasons, and highlighted source evidence.
2. **Local Document & Database Q&A (P7):** Uploads `.pdf`, `.txt`, `.docx`, or `.csv` files into isolated workspaces, answers questions using local search (or safe read-only SQL `SELECT` queries for CSV tables) with an optional local model (`Qwen3.5-4B-Q4_K_M`), and automatically runs the Verification Engine on every answer before displaying it.

---

## 2. Machine Requirements & First-Run Setup

### Tested Environment
- **Host machine tested:** MacBook Air, `Apple M5`, `16 GB` RAM, `macOS 27.2.1`
- **Docker container limits tested:** `10` CPUs, `7.653 GiB` RAM allocated to Docker (`6.061 GiB` peak RSS with all 5 models loaded)
- **Software needed:** Docker Desktop (or Docker Engine + Compose), Python `3.11+` (for first-time model download only if `models/` is not bundled)

### First-Run Model Download (Required Once If `models/` Is Missing)
A fresh Git clone already includes the `2.6 KB` calibrated scorer (`models/calibrator.joblib`), so `/api/v1/health` starts in `"calibrated"` state once the model weights are downloaded. If the `models/` folder does not already include the large weights, run once while connected to the internet:

```bash
python3 -m venv .venv && .venv/bin/pip install huggingface-hub
.venv/bin/python scripts/download_models.py --include-llm
```

- **Measured first-run download size (with `--include-llm`):** **`5.0 GB`** total on disk:
  - `BAAI__bge-small-en-v1.5`: `269 MB`
  - `cross-encoder__ms-marco-MiniLM-L6-v2`: `205 MB`
  - `cross-encoder__nli-deberta-v3-base`: `1.4 GB`
  - `KRLabsOrg__lettucedect-base-modernbert-en-v1`: `586 MB`
  - `Qwen3.5-4B-Q4_K_M.gguf` (optional P7 generator): `2.6 GB` (`~2.4 GB` total for the 4 verification models if `--include-llm` is omitted)
- **Measured first-run download time:** **`1,547.45 s` (~25 minutes 47 seconds)** on our connection (`huggingface_hub` download).
- Once downloaded, SatyaCheck runs **100% offline** (`OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`).

---

## 3. How to Start & Demo SatyaCheck

### Normal Local Start (One Command)
```bash
./scripts/demo_start.sh
```
This script:
1. Starts `docker compose up -d`.
2. Waits for `http://localhost:8000/api/v1/health` to report `"status": "ok"` and `"calibration_status": "calibrated"`.
3. Runs a warm-up `/verify` and `/ask` call, runs the three mandatory safety checks, and verifies the frontend dashboard is reachable.
4. Opens at **Dashboard:** `http://localhost:5173` (and **API docs:** `http://localhost:8000/docs`).

To stop SatyaCheck:
```bash
docker compose down
```

### Temporary Remote Share Link (Password-Protected)
If a remote reviewer needs temporary access:
```bash
SHARE_USER=satyacheck SHARE_PASSWORD='choose-a-strong-password' ./scripts/share.sh
```
- Protects the app with Nginx HTTP Basic Auth and a `25 MB` upload size limit (`HTTP 413` above `25 MB`).
- Unauthenticated requests are rejected with `HTTP 401 Unauthorized`.
- **Important:** The `https://*.trycloudflare.com` link only works while `./scripts/share.sh` is running. Press **`Ctrl+C`** immediately after the review to shut down the tunnel and revoke external access.

---

## 4. How to Run the Three Mandatory Safety Checks

Given the evidence `"Semester 3. Total students: 60. The lab has 20 computers and opens at 8 AM on weekdays."`, none of these three false statements may return `ACCEPT`:

1. `"There are 3 students."` (numeric trap)
2. `"The lab has 60 computers."` (right number attached to the wrong entity)
3. `"The lab does not open on weekdays."` (negation flip)

They run automatically inside `./scripts/demo_start.sh`, or manually with:

```bash
for claim in \
  "There are 3 students." \
  "The lab has 60 computers." \
  "The lab does not open on weekdays."; do
  curl -s -X POST http://localhost:8000/api/v1/verify \
    -H "Content-Type: application/json" \
    -d "{\"response_text\": \"$claim\", \"source_context\": [\"Semester 3. Total students: 60. The lab has 20 computers and opens at 8 AM on weekdays.\"]}"
  echo ""
done
```
Expected result (measured in Docker): all three return `"verdict": "misleading"` and `"recommendation": "REJECT"`.

---

## 5. Measured Evaluation Results (RAGTruth Held-Out Test Set)

All numbers below come from **all `1,780` previously unused `split == "test"` rows** (`offset > 920`) of the public `ParticleMedia/RAGTruth` dataset (no training rows or previously tuned slices included):

| Task Slice | Rows (`n`) | Precision (`95% CI`) | Recall (`95% CI`) | F1 (`95% CI`) | False-Positive Rate (`95% CI`) | p50 Latency | p95 Latency |
|---|---:|---|---|---|---|---:|---:|
| **Overall** | **1,780** | **0.7643** `[0.7337, 0.7924]` | **0.8444** `[0.8162, 0.8689]` | **0.8024** `[0.7783, 0.8235]` | **0.1793** `[0.1573, 0.2036]` | `2.43 s` | **`5.39 s`** |
| `Data2txt` | 880 | `0.8792` `[0.8497, 0.9036]` | `0.8746` `[0.8447, 0.8993]` | `0.8769` `[0.8566, 0.8967]` | `0.2166` `[0.1746, 0.2654]` | `3.58 s` | `6.29 s` |
| `QA` | 900 | **`0.4937`** `[0.4309, 0.5567]` | `0.7375` `[0.6643, 0.7995]` | `0.5915` `[0.5313, 0.6475]` | `0.1635` `[0.1386, 0.1919]` | `1.23 s` | `2.96 s` |

### Key Takeaway on Quality
- **QA weakness:** On the `900` `QA` rows, precision is **`0.4937` (`95% CI [0.4309, 0.5567]`)** — about half of flagged clean QA answers are false alarms (`FPR = 16.35%`). Overall false-positive rate across the `1,780` rows is **`17.93%` (`[15.73%, 20.36%]`)**.

### Long-Input Docker Stress Test (`100` Longest Rows, `4,602–7,255` Chars)
- Measured inside Docker (`max_verify_seconds = 6.0` wall-clock cap):
  - **`p50`:** `6.256 s`
  - **`p95`:** `8.263 s`
  - **`max`:** `9.200 s` (**all `100/100` finished under the `10 s` limit**)
  - **Partial results:** **`100 / 100`** hit the `6.0 s` budget on these ultra-long inputs and intentionally returned partial results (`unfinished_checks` populated, routed to `HUMAN_REVIEW`).

---

## 6. Known Issues & Limitations

1. **Long-input partial results:** Responses + contexts around `4,600–7,255` chars exceed the `6.0 s` CPU budget inside Docker and return partial results flagged `HUMAN_REVIEW` so no request stalls past `10 s`. Full verification completes reliably within `< 6 s` for shorter inputs (tested up to `~2,024` response chars / `~3,552` context chars on RAGTruth).
2. **Summarisation not tested:** The `1,780`-row unused RAGTruth slice contained only `Data2txt` and `QA` rows (`0` summarisation rows evaluated).
3. **ModernBERT span detector is not fine-tuned:** SatyaCheck runs the base pre-trained `KRLabsOrg/lettucedect-base-modernbert-en-v1` weights, which contributes to the `49.37%` QA precision / `17.93%` overall FPR.
4. **No production authentication or multi-tenant security:** Local workspaces isolate data folders by workspace ID, and `scripts/share.sh` adds only temporary single-password HTTP Basic Auth for demo tunneling. There are no user accounts, RBAC, TLS termination inside the app itself, or rate limiting.

---

## 7. What Is Not Done Yet

- **Official Organiser Benchmark & Evaluation Harness:** Not received (`ml/data/organiser/` contains the ready loader and a format test, not official data).
- **GPU Fine-Tuning of ModernBERT Span Detector:** `NOT DONE` (training requires an external GPU; a Colab notebook `ml/train/train_span_detector.ipynb` is prepared, while inference uses the base weights).

---

## 8. Recommended Next Steps (Priority Order)

1. **Run Official Organiser Evaluation:** Place the organisers' benchmark dataset and harness into `ml/data/organiser/` and run `ml/eval/run.py` inside Docker to record official scores.
2. **Fine-Tune ModernBERT on GPU:** Execute `ml/train/train_span_detector.ipynb` on Colab/cloud GPU using RAGTruth train split + synthetic negatives/paraphrases to improve `QA` precision (currently `0.4937`) and lower `FPR` (currently `17.93%`), then re-evaluate on unused held-out rows.
3. **Convert NLI (`nli-deberta-v3-base`) to ONNX int8 & Profile Long Inputs:** Exporting NLI to int8 ONNX is expected to speed up CPU inference so longer `4,600+` char inputs finish full checks before the `6.0 s` wall-clock cap.
4. **Evaluate Summarisation:** Benchmark `RAGTruth` `Summary` task rows separately to measure domain generalization.
5. **Production Hardening (Before Any Real Deployment):** Add proper authentication/RBAC, per-IP rate limiting, persistent volume backups, and structured audit log retention.
