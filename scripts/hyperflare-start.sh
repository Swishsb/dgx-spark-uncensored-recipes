#!/usr/bin/env bash
# Start the exported HyperFlare pure-Rust server for MODEL=nano (default) or MODEL=glimmer
# in the background via systemd --user. Switching models automatically stops the previous HyperFlare service.
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ "$MODEL" == "all" ]]; then
  echo "ERROR: Start one model at a time: MODEL=nano ./scripts/hyperflare-start.sh  or  MODEL=glimmer ./scripts/hyperflare-start.sh" >&2
  exit 1
fi

RECORD_KEY=""
DEFAULT_K=""
if [[ "$MODEL" == "nano" ]]; then
  case "$FLARE_MODE" in
    OPT1)  DEFAULT_K=5 ;;
    OPT2a) DEFAULT_K=3 ;;
    OPT3)  DEFAULT_K=7 ;;
    *)
      echo "ERROR: Unknown FLARE_MODE='$FLARE_MODE' (expected OPT1, OPT2a, or OPT3)." >&2
      exit 1
      ;;
  esac
  RECORD_KEY="$(_flare_core_record_key_for nano)"
elif [[ "$MODEL" == "glimmer" ]]; then
  case "$GLIMMER_KV_DTYPE" in
    fp8|bf16) ;;
    *)
      echo "ERROR: Unknown GLIMMER_KV_DTYPE='$GLIMMER_KV_DTYPE' (expected fp8 or bf16)." >&2
      exit 1
      ;;
  esac
  DEFAULT_K="$GLIMMER_FLARE_DRAFT_TOKENS"
  RECORD_KEY="$(_flare_core_record_key_for glimmer)"
fi

case "$FLARE_MTP_ADAPTIVE_VERIFICATION" in
  auto|1|on|0|off) ;;
  *)
    echo "ERROR: Unknown FLARE_MTP_ADAPTIVE_VERIFICATION='$FLARE_MTP_ADAPTIVE_VERIFICATION' (expected auto, 1/on, or 0/off)." >&2
    exit 1
    ;;
esac
if [[ -n "$FLARE_SERVE_MAX_CONCURRENCY" ]]; then
  if [[ ! "$FLARE_SERVE_MAX_CONCURRENCY" =~ ^[0-9]+$ ]] || (( FLARE_SERVE_MAX_CONCURRENCY < 1 )); then
    echo "ERROR: Invalid FLARE_SERVE_MAX_CONCURRENCY='$FLARE_SERVE_MAX_CONCURRENCY' (expected integer >= 1)." >&2
    exit 1
  fi
fi
case "$FLARE_LOSSLESS_KV_COMPRESSION" in
  ""|off|cpu|gpu) ;;
  *)
    echo "ERROR: Unknown FLARE_LOSSLESS_KV_COMPRESSION='$FLARE_LOSSLESS_KV_COMPRESSION' (expected empty, off, cpu, or gpu)." >&2
    exit 1
    ;;
esac
if [[ -n "$FLARE_KV_CACHE_EXTEND" ]]; then
  case "$FLARE_KV_CACHE_EXTEND" in
    off|auto|ram) ;;
    *)
      if [[ ! "$FLARE_KV_CACHE_EXTEND" =~ ^[0-9]+[kKmMgG]?$ ]]; then
        echo "ERROR: Invalid FLARE_KV_CACHE_EXTEND='$FLARE_KV_CACHE_EXTEND' (expected off, auto, ram, or token count like 512k/2M)." >&2
        exit 1
      fi
      ;;
  esac
fi

PIN_CPUS="$(_resolve_cpu_affinity)"

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "ERROR: systemd --user session is not reachable (check XDG_RUNTIME_DIR / DBus over SSH)." >&2
  exit 1
fi

# Enforce mutual exclusion with all other GPU engines on shared 128 GB unified memory.
_assert_no_other_engines hyperflare

FLARE_BIN="${FLARE_BIN:-$FLARE_ROOT/hyperflare/flare-cli/target/release/flare}"
MODE_CORE_RECORD="$FLARE_ROOT/core-${RECORD_KEY}.path"
MODE_MTP_RECORD="$FLARE_ROOT/core-${RECORD_KEY}.mtp"
MODE_CONC_RECORD="$FLARE_ROOT/core-${RECORD_KEY}.concurrency"

if [[ ! -x "$FLARE_BIN" ]]; then
  echo "ERROR: flare binary not found at $FLARE_BIN. Run ./scripts/hyperflare-build.sh first." >&2
  exit 1
fi

PACKAGE=""
if [[ -n "${FLARE_PACKAGE:-}" ]]; then
  PACKAGE="$FLARE_PACKAGE"
elif [[ -f "$MODE_CORE_RECORD" ]]; then
  RECORDED="$(head -n 1 "$MODE_CORE_RECORD" | tr -d '\r\n')"
  if [[ -n "$RECORDED" && -f "$RECORDED" ]]; then
    PACKAGE="$RECORDED"
  fi
fi

if [[ -z "$PACKAGE" || ! -f "$PACKAGE" ]]; then
  echo "ERROR: No exported core recorded for MODEL=$MODEL ($MODE_CORE_RECORD)." >&2
  if [[ "$MODEL" == "nano" ]]; then
    echo "Run: MODEL=nano FLARE_MODE=$FLARE_MODE ./scripts/hyperflare-export.sh  (include matching opt-in export env vars for key '$RECORD_KEY')" >&2
  else
    echo "Run: MODEL=glimmer GLIMMER_KV_DTYPE=$GLIMMER_KV_DTYPE ./scripts/hyperflare-export.sh  (include matching opt-in export env vars for key '$RECORD_KEY')" >&2
  fi
  echo "(Or pass an explicit core path via FLARE_PACKAGE=/path/to/model.safetensors)" >&2
  exit 1
fi

if [[ -z "${MTP_DRAFT_TOKENS:-}" && -z "${FLARE_PACKAGE:-}" && -f "$MODE_MTP_RECORD" ]]; then
  RECORDED_K="$(head -n 1 "$MODE_MTP_RECORD" | tr -d '\r\n')"
  if [[ "$RECORDED_K" =~ ^[0-9]+$ ]]; then
    DEFAULT_K="$RECORDED_K"
  fi
fi
DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-$DEFAULT_K}"

# Defeat flare run's DGX Spark unified_dedicated auto-cap (C=8) when the core was exported for C>8.
EFFECTIVE_SERVE_CONCURRENCY="$FLARE_SERVE_MAX_CONCURRENCY"
if [[ -z "$EFFECTIVE_SERVE_CONCURRENCY" && -z "${FLARE_PACKAGE:-}" && -f "$MODE_CONC_RECORD" ]]; then
  RECORDED_CONC="$(head -n 1 "$MODE_CONC_RECORD" | tr -d '\r\n')"
  if [[ "$RECORDED_CONC" =~ ^[0-9]+$ ]] && (( RECORDED_CONC > 8 )); then
    EFFECTIVE_SERVE_CONCURRENCY="$RECORDED_CONC"
  fi
fi

# Probe supported flare run flags BEFORE stopping any live service.
FLARE_PASS_KV_CODEC=""
FLARE_PASS_KV_EXTEND=""
if [[ -n "$FLARE_LOSSLESS_KV_COMPRESSION" || -n "$FLARE_KV_CACHE_EXTEND" ]]; then
  FLARE_RUN_HELP="$("$FLARE_BIN" run --help 2>&1 || true)"
  if [[ -n "$FLARE_LOSSLESS_KV_COMPRESSION" ]] && printf '%s\n' "$FLARE_RUN_HELP" | grep -Fq -- "--lossless-kv-compression"; then
    FLARE_PASS_KV_CODEC="$FLARE_LOSSLESS_KV_COMPRESSION"
  fi
  if [[ -n "$FLARE_KV_CACHE_EXTEND" ]]; then
    if printf '%s\n' "$FLARE_RUN_HELP" | grep -Fq -- "--kv-cache-extend"; then
      FLARE_PASS_KV_EXTEND="$FLARE_KV_CACHE_EXTEND"
    else
      echo "ERROR: FLARE_KV_CACHE_EXTEND='$FLARE_KV_CACHE_EXTEND' requested --kv-cache-extend, but installed flare does not support it." >&2
      exit 1
    fi
  fi
fi

# Stop any existing HyperFlare service first (makes model switching 1 command)
for svc in "$FLARE_SERVICE" "nemochonk-hyperflare"; do
  systemctl --user stop "${svc}.service" >/dev/null 2>&1 || true
  systemctl --user reset-failed "${svc}.service" >/dev/null 2>&1 || true
done

# Check for any other active CUDA compute processes holding unified memory
if [[ "${FORCE:-0}" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  ACTIVE_GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -n "$ACTIVE_GPU_APPS" ]]; then
    echo "ERROR: Another CUDA compute process is currently using the GPU:" >&2
    echo "$ACTIVE_GPU_APPS" >&2
    echo "Stop it first to avoid UMA OOM (or set FORCE=1 to override)." >&2
    exit 1
  fi
fi

CMD=(
  "$FLARE_BIN" run "$PACKAGE"
  --offline
  --gpus 0
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --scheduler-policy "$FLARE_SCHEDULER_POLICY"
  --mtp-draft-tokens "$DRAFT_TOKENS"
)
if [[ -n "$EFFECTIVE_SERVE_CONCURRENCY" ]]; then
  CMD+=(--max-concurrency "$EFFECTIVE_SERVE_CONCURRENCY")
fi
if [[ "$FLARE_MTP_ADAPTIVE_VERIFICATION" == "1" || "$FLARE_MTP_ADAPTIVE_VERIFICATION" == "on" ]]; then
  CMD+=(--mtp-adaptive-verification)
elif [[ "$FLARE_MTP_ADAPTIVE_VERIFICATION" == "0" || "$FLARE_MTP_ADAPTIVE_VERIFICATION" == "off" ]]; then
  CMD+=(--no-mtp-adaptive-verification)
fi
if [[ -n "$FLARE_PASS_KV_CODEC" ]]; then
  CMD+=(--lossless-kv-compression "$FLARE_PASS_KV_CODEC")
fi
if [[ -n "$FLARE_PASS_KV_EXTEND" ]]; then
  CMD+=(--kv-cache-extend "$FLARE_PASS_KV_EXTEND")
fi

# Local development-signed cores require explicit publisher approval on unattended
# first use under systemd --user (no TTY). Derive the exact SHA-256 fingerprint
# for the `local-development` profile in ~/.config/flare/development-publisher.json.
DEV_PUB_JSON="$HOME/.config/flare/development-publisher.json"
if [[ -f "$DEV_PUB_JSON" ]]; then
  DEV_FP="$(python3 -c '
import hashlib, json, sys
data = json.load(open(sys.argv[1]))
if not isinstance(data, list):
    sys.exit(1)
entry = next((e for e in data if isinstance(e, dict) and (e.get("namespace") == "local-development" or e.get("development") is True)), None)
if entry is None:
    sys.exit(1)
pk = entry.get("public_key")
raw = bytes.fromhex(pk) if isinstance(pk, str) else bytes(pk)
if len(raw) != 32:
    sys.exit(1)
print(hashlib.sha256(raw).hexdigest())
' "$DEV_PUB_JSON")" || {
    echo "ERROR: Failed to parse local-development public_key from $DEV_PUB_JSON." >&2
    exit 1
  }
  CMD+=(--dangerously-approve-key "$DEV_FP" --dangerously-accept-publisher local-development)
fi

if [[ -n "$FLARE_MEMORY_LIMIT" ]]; then
  CMD+=(--memory-limit "$FLARE_MEMORY_LIMIT")
fi

mkdir -p "$FLARE_ROOT"
API_KEY_FILE="$FLARE_ROOT/.api_key"
CLEANUP_API_KEY=0
trap 'if [[ "$CLEANUP_API_KEY" == "1" ]]; then rm -f "$API_KEY_FILE"; fi' EXIT

if [[ -n "$API_KEY" ]]; then
  umask 077
  printf '%s' "$API_KEY" > "$API_KEY_FILE"
  CLEANUP_API_KEY=1
  CMD+=(--api-key-file "$API_KEY_FILE")
else
  rm -f "$API_KEY_FILE"
fi

if [[ -n "${EXTRA_FLARE_ARGS:-}" ]]; then
  set -f
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_FLARE_ARGS})
  set +f
fi

SYSTEMD_PROPS=(
  --property=LimitMEMLOCK=infinity
  --setenv="HOME=$HOME"
)
if [[ -n "$PIN_CPUS" ]]; then
  SYSTEMD_PROPS+=(--property="CPUAffinity=$PIN_CPUS")
fi

echo "Starting HyperFlare (${FLARE_SERVICE}.service)..."
echo "  Model:   $MODEL ($RECORD_KEY) -> $SERVED_MODEL_NAME"
echo "  Package: $PACKAGE"
echo "  Config:  drafts=$DRAFT_TOKENS, mem=$FLARE_MEMORY_LIMIT, policy=$FLARE_SCHEDULER_POLICY, serve_concurrency=${EFFECTIVE_SERVE_CONCURRENCY:-auto}, adaptive_verify=$FLARE_MTP_ADAPTIVE_VERIFICATION, kv_codec=${FLARE_LOSSLESS_KV_COMPRESSION:-default}, cpu_pin=${PIN_CPUS:-off}"
echo "  Listen:  http://${HOST}:${PORT}/v1"

systemd-run --user --unit="$FLARE_SERVICE" --collect \
  "${SYSTEMD_PROPS[@]}" \
  "${CMD[@]}" >/dev/null

CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "Waiting for HyperFlare on http://${PROBE_HOST}:${PORT}/v1/models (usually ~15-45s)..."
MAX_WAIT=180
ELAPSED=0
while (( ELAPSED < MAX_WAIT )); do
  UNIT_STATE="$(systemctl --user is-active "${FLARE_SERVICE}.service" 2>/dev/null || true)"
  if [[ "$UNIT_STATE" == "failed" ]] || { (( ELAPSED >= 4 )) && [[ "$UNIT_STATE" != "active" && "$UNIT_STATE" != "activating" ]]; }; then
    echo "ERROR: ${FLARE_SERVICE}.service exited during startup (state: ${UNIT_STATE:-unknown}). Last 60 log lines:" >&2
    journalctl --user -u "${FLARE_SERVICE}.service" -n 60 --no-pager >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 5 ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} "http://${PROBE_HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    CLEANUP_API_KEY=0
    echo "[OK] HyperFlare is ready at http://${PROBE_HOST}:${PORT}/v1 (model: ${SERVED_MODEL_NAME}) in ${ELAPSED}s!"
    echo "Follow logs with: journalctl --user -u ${FLARE_SERVICE}.service -f"
    exit 0
  fi
  sleep 2
  ELAPSED=$((ELAPSED + 2))
done

echo "ERROR: Timed out after ${MAX_WAIT}s waiting for HyperFlare. Check logs: journalctl --user -u ${FLARE_SERVICE}.service -f" >&2
exit 1
