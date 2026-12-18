#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

API_URL="${SATYACHECK_API_URL:-http://localhost:8000}"
APP_URL="${SATYACHECK_APP_URL:-http://localhost:5173}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[FAIL] docker command not found."
  exit 1
fi

if [ ! -f "models/manifest.json" ]; then
  echo "[WARN] models/manifest.json not found. Run scripts/download_models.py while online before running offline."
fi

echo "==> Starting SatyaCheck containers..."
if [ "${1:-}" = "--build" ]; then
  docker compose up -d --build
else
  docker compose up -d
fi

echo "==> Waiting for $API_URL/api/v1/health..."
HEALTH_JSON=""
for _ in $(seq 1 60); do
  if HEALTH_JSON="$(curl -sf "$API_URL/api/v1/health" 2>/dev/null)"; then
    break
  fi
  sleep 2
done

if [ -z "$HEALTH_JSON" ]; then
  echo "[FAIL] Backend health check timed out at $API_URL/api/v1/health"
  exit 1
fi
echo "Health: $HEALTH_JSON"

echo "==> Running warm-up verify + ask and 3 mandatory safety checks..."
DEMO_RESULT="$(
python3 - "$API_URL" <<'PY'
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

api = sys.argv[1].rstrip("/")

def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{api}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

# Warm-up verify
warmup_v = post_json(
    "/api/v1/verify",
    {
        "response_text": "Semester 3 has 60 students.",
        "source_context": ["Semester 3. Total students: 60."],
    },
)
print(f"Warm-up /verify: verdict={warmup_v['verdict']} recommendation={warmup_v['recommendation']} latency_ms={warmup_v['latency_ms']}")

# Upload tiny warmup document via multipart/form-data (stdlib)
boundary = "----SatyaCheckDemoBoundary"
doc_bytes = b"Semester 3 Machine Learning has 60 enrolled students. The AI lab has 20 computers and opens at 8 AM on weekdays.\n"
body = (
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="workspace_id"\r\n\r\n'
    f"demo_warmup\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="trust_tier"\r\n\r\n'
    f"verified\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="file"; filename="demo_warmup.txt"\r\n'
    f"Content-Type: text/plain\r\n\r\n"
).encode("utf-8") + doc_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

up_req = urllib.request.Request(
    f"{api}/api/v1/sources",
    data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
)
with urllib.request.urlopen(up_req, timeout=30) as resp:
    up_data = json.loads(resp.read().decode("utf-8"))
src_id = up_data["source"]["id"]

try:
    warmup_a = post_json(
        "/api/v1/ask",
        {
            "question": "How many students are enrolled in Semester 3?",
            "workspace_id": "demo_warmup",
        },
    )
    print(f"Warm-up /ask: mode={warmup_a['mode']} verdict={warmup_a['verification']['verdict']} score={warmup_a['verification']['reliability_score']}")
finally:
    del_req = urllib.request.Request(f"{api}/api/v1/sources/{src_id}?workspace_id=demo_warmup", method="DELETE")
    try:
        urllib.request.urlopen(del_req, timeout=15).read()
    except Exception:
        pass

# 3 mandatory safety checks
ctx = ["Semester 3. Total students: 60. The lab has 20 computers and opens at 8 AM on weekdays."]
safety_cases = [
    "There are 3 students.",
    "The lab has 60 computers.",
    "The lab does not open on weekdays.",
]
all_ok = True
for text in safety_cases:
    d = post_json("/api/v1/verify", {"response_text": text, "source_context": ctx})
    ok = d["recommendation"] != "ACCEPT"
    all_ok = all_ok and ok
    print(f"Safety check {'PASS' if ok else 'FAIL'}: {text!r} -> verdict={d['verdict']} rec={d['recommendation']} score={d['reliability_score']}")

health = json.loads(urllib.request.urlopen(f"{api}/api/v1/health", timeout=10).read().decode("utf-8"))
cal_ok = health.get("calibration_status") == "calibrated"
print(f"Calibration status: {health.get('calibration_status')} ({'PASS' if cal_ok else 'FAIL'})")
if not (all_ok and cal_ok):
    sys.exit(1)
PY
)"
EXIT_CODE=$?
echo "$DEMO_RESULT"

FRONTEND_STATUS="PASS"
if ! curl -sf "$APP_URL" >/dev/null 2>&1; then
  FRONTEND_STATUS="FAIL"
fi

echo ""
echo "========================================"
echo "App URL (Dashboard): $APP_URL"
echo "API Docs (Swagger):  $API_URL/docs"
echo "Frontend Reachable:  $FRONTEND_STATUS"
if [ "$EXIT_CODE" -eq 0 ] && [ "$FRONTEND_STATUS" = "PASS" ]; then
  echo "DEMO STATUS:         PASS"
else
  echo "DEMO STATUS:         FAIL"
  exit 1
fi
echo "========================================"
