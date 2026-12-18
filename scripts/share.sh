#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SHARE_USER="${SHARE_USER:-satyacheck}"
SHARE_PASSWORD="${SHARE_PASSWORD:-}"
FRONTEND_URL="${SATYACHECK_APP_URL:-http://localhost:5173}"
GATE_ONLY=0
SMOKE_SECONDS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --test-gate-only)
      GATE_ONLY=1
      shift
      ;;
    --smoke)
      SMOKE_SECONDS="${2:-12}"
      shift 2
      ;;
    *)
      echo "Usage: SHARE_PASSWORD=<secret> ./scripts/share.sh [--test-gate-only | --smoke SECONDS]"
      exit 2
      ;;
  esac
done

if [ -z "$SHARE_PASSWORD" ]; then
  echo "[FAIL] SHARE_PASSWORD is not set."
  echo "Run: SHARE_USER=satyacheck SHARE_PASSWORD='your-strong-password' ./scripts/share.sh"
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[FAIL] cloudflared is not installed. Install with: brew install cloudflared"
  exit 1
fi

TUNNEL_PID=""
TUNNEL_LOG=""

cleanup() {
  echo ""
  echo "==> Stopping share tunnel and restoring local unauthenticated frontend..."
  if [ -n "$TUNNEL_PID" ] && kill -0 "$TUNNEL_PID" >/dev/null 2>&1; then
    kill "$TUNNEL_PID" >/dev/null 2>&1 || true
    wait "$TUNNEL_PID" >/dev/null 2>&1 || true
  fi
  [ -n "$TUNNEL_LOG" ] && rm -f "$TUNNEL_LOG"
  SHARE_PASSWORD="" SHARE_USER="$SHARE_USER" docker compose up -d --no-deps frontend >/dev/null 2>&1 || true
  echo "Tunnel stopped and local frontend restored."
}
trap cleanup EXIT INT TERM

echo "==> Enabling Basic Auth + 25 MB upload limit on frontend..."
docker compose build frontend >/dev/null
SHARE_USER="$SHARE_USER" SHARE_PASSWORD="$SHARE_PASSWORD" docker compose up -d --no-deps frontend

for _ in $(seq 1 30); do
  CODE="$(curl -s -o /dev/null -w "%{http_code}" "$FRONTEND_URL/" || echo "000")"
  if [ "$CODE" = "401" ]; then
    break
  fi
  sleep 1
done

UNAUTH_CODE="$(curl -s -o /dev/null -w "%{http_code}" "$FRONTEND_URL/")"
AUTH_CODE="$(curl -s -o /dev/null -w "%{http_code}" -u "$SHARE_USER:$SHARE_PASSWORD" "$FRONTEND_URL/")"
UNAUTH_API_CODE="$(curl -s -o /dev/null -w "%{http_code}" "$FRONTEND_URL/api/v1/health")"
echo "Local gate check: unauth=/ -> HTTP $UNAUTH_CODE, unauth=/api/v1/health -> HTTP $UNAUTH_API_CODE, auth=/ -> HTTP $AUTH_CODE"

if [ "$UNAUTH_CODE" != "401" ] || [ "$UNAUTH_API_CODE" != "401" ] || [ "$AUTH_CODE" != "200" ]; then
  echo "[FAIL] Auth gate verification failed."
  exit 1
fi
echo "GATE CHECK: PASS (unauthenticated requests refused with 401; authenticated returns 200)"

if [ "$GATE_ONLY" -eq 1 ]; then
  exit 0
fi

TUNNEL_LOG="$(mktemp /tmp/satyacheck_cloudflared.XXXXXX.log)"
echo "==> Starting Cloudflare Quick Tunnel to $FRONTEND_URL ..."
cloudflared tunnel --no-autoupdate --url "$FRONTEND_URL" >"$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

PUBLIC_URL=""
for _ in $(seq 1 40); do
  PUBLIC_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)"
  if [ -n "$PUBLIC_URL" ]; then
    break
  fi
  if ! kill -0 "$TUNNEL_PID" >/dev/null 2>&1; then
    echo "[FAIL] cloudflared exited early:"
    cat "$TUNNEL_LOG"
    exit 1
  fi
  sleep 1
done

if [ -z "$PUBLIC_URL" ]; then
  echo "[FAIL] Timed out waiting for trycloudflare.com URL:"
  cat "$TUNNEL_LOG"
  exit 1
fi

echo ""
echo "========================================"
echo "SHARE URL:  $PUBLIC_URL"
echo "USERNAME:   $SHARE_USER"
echo "UPLOAD MAX: 25 MB (client_max_body_size 25m)"
echo "IMPORTANT:  This link works ONLY while scripts/share.sh is running."
echo "            Press Ctrl+C to stop the tunnel immediately after your demo."
echo "========================================"

# Verify remote tunnel gate once DNS propagates
TUNNEL_UNAUTH="000"
TUNNEL_AUTH="000"
for _ in $(seq 1 15); do
  TUNNEL_UNAUTH="$(curl -s -o /dev/null -w "%{http_code}" "$PUBLIC_URL/" 2>/dev/null)" || true
  if [ "$TUNNEL_UNAUTH" = "401" ]; then
    TUNNEL_AUTH="$(curl -s -o /dev/null -w "%{http_code}" -u "$SHARE_USER:$SHARE_PASSWORD" "$PUBLIC_URL/" 2>/dev/null)" || true
    break
  fi
  sleep 2
done
echo "Remote tunnel gate check: unauth -> HTTP $TUNNEL_UNAUTH, auth -> HTTP $TUNNEL_AUTH"

if [ "$SMOKE_SECONDS" -gt 0 ]; then
  sleep "$SMOKE_SECONDS"
  exit 0
fi

wait "$TUNNEL_PID"
