#!/bin/sh
set -eu

CONF="/etc/nginx/conf.d/default.conf"
HTPASSWD="/etc/nginx/.htpasswd"
USER="${SHARE_USER:-satyacheck}"
PASS="${SHARE_PASSWORD:-}"

if [ -n "$PASS" ]; then
  htpasswd -nbm "$USER" "$PASS" > "$HTPASSWD"
  chown root:nginx "$HTPASSWD" 2>/dev/null || true
  chmod 640 "$HTPASSWD"
  sed -i 's|# AUTH_BASIC_PLACEHOLDER|auth_basic "SatyaCheck Restricted Demo";\n    auth_basic_user_file /etc/nginx/.htpasswd;|' "$CONF"
  echo "[share-auth] Basic authentication enabled for user '$USER'."
else
  rm -f "$HTPASSWD"
  sed -i 's|# AUTH_BASIC_PLACEHOLDER|auth_basic off;|' "$CONF"
fi
