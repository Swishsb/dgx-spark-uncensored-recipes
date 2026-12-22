#!/usr/bin/env bash
# Stop the llama-swap auto-swap proxy service (and any active child HyperFlare model process).
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if ! command -v systemctl >/dev/null 2>&1; then
  echo "systemctl not found." >&2
  exit 1
fi

STOPPED=0
if systemctl --user is-active --quiet "${LLAMA_SWAP_SERVICE}.service" 2>/dev/null; then
  echo "Stopping ${LLAMA_SWAP_SERVICE}.service..."
  systemctl --user stop "${LLAMA_SWAP_SERVICE}.service"
  STOPPED=1
fi
systemctl --user reset-failed "${LLAMA_SWAP_SERVICE}.service" >/dev/null 2>&1 || true

rm -f "$FLARE_ROOT/.llama-swap.env"

if (( STOPPED == 1 )); then
  echo "[OK] Stopped ${LLAMA_SWAP_SERVICE}.service."
else
  echo "No active llama-swap service (${LLAMA_SWAP_SERVICE}.service) found."
fi
