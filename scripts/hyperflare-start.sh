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

DEFAULT_K=""
EXPLICIT_RECORD="$FLARE_CORE_RECORD"
if [[ "$MODEL" == "nano" ]]; then
  DEFAULT_K="$(_nano_export_draft_tokens)"
  if [[ -z "$EXPLICIT_RECORD" && -n "$NANO_CORE_RECORD" ]]; then
    EXPLICIT_RECORD="$NANO_CORE_RECORD"
  fi
elif [[ "$MODEL" == "glimmer" ]]; then
  case "$GLIMMER_KV_DTYPE" in
    fp8|bf16) ;;
    *)
      echo "ERROR: Unknown GLIMMER_KV_DTYPE='$GLIMMER_KV_DTYPE' (expected fp8 or bf16)." >&2
      exit 1
      ;;
  esac
  DEFAULT_K="$(_glimmer_export_draft_tokens)"
  if [[ -z "$EXPLICIT_RECORD" && -n "$GLIMMER_CORE_RECORD" ]]; then
    EXPLICIT_RECORD="$GLIMMER_CORE_RECORD"
  fi
fi

if [[ -n "$FLARE_SERVE_DRAFT_TOKENS" ]]; then
  if ! _uint_in_range "$FLARE_SERVE_DRAFT_TOKENS" 0 64; then
    echo "ERROR: Invalid FLARE_SERVE_DRAFT_TOKENS='$FLARE_SERVE_DRAFT_TOKENS' (expected canonical integer >= 0)." >&2
    exit 1
  fi
fi

case "$FLARE_MTP_ADAPTIVE_VERIFICATION" in
  auto|1|on|0|off) ;;
  *)
    echo "ERROR: Unknown FLARE_MTP_ADAPTIVE_VERIFICATION='$FLARE_MTP_ADAPTIVE_VERIFICATION' (expected auto, 1/on, or 0/off)." >&2
    exit 1
    ;;
esac
for _cvar in FLARE_SERVE_MAX_CONCURRENCY NANO_SERVE_MAX_CONCURRENCY GLIMMER_SERVE_MAX_CONCURRENCY; do
  _cval="${!_cvar:-}"
  if [[ -n "$_cval" ]] && ! _uint_in_range "$_cval" 1 64; then
    echo "ERROR: Invalid ${_cvar}='${_cval}' (expected canonical integer 1..64)." >&2
    exit 1
  fi
done
unset _cvar _cval
case "$FLARE_LOSSLESS_KV_COMPRESSION" in
  ""|off|cpu|gpu) ;;
  *)
    echo "ERROR: Unknown FLARE_LOSSLESS_KV_COMPRESSION='$FLARE_LOSSLESS_KV_COMPRESSION' (expected empty, off, cpu, or gpu)." >&2
    exit 1
    ;;
esac
_validate_ip_host "$HOST"
if ! _uint_in_range "$PORT" 1 65535; then
  echo "ERROR: Invalid PORT='$PORT' (expected canonical integer 1..65535)." >&2
  exit 1
fi
_validate_served_model_name "$SERVED_MODEL_NAME" "SERVED_MODEL_NAME"
_validate_api_key "$API_KEY"
_validate_memory_limit "$FLARE_MEMORY_LIMIT"
_validate_kv_cache_extend "$FLARE_KV_CACHE_EXTEND"
_validate_kv_cache_limit "$FLARE_KV_CACHE_LIMIT"
_validate_prefix_cache_memory "$FLARE_PREFIX_CACHE_MEMORY"
_validate_prefix_cache_disk "$FLARE_PREFIX_CACHE_DISK"
_validate_prefix_cache_disk_limit "$FLARE_PREFIX_CACHE_DISK_LIMIT"
_validate_drain_on_shutdown "$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN"
_validate_max_age "$FLARE_PREFIX_CACHE_MAX_AGE"
_validate_sleep_on_idle "$FLARE_SLEEP_ON_IDLE"
WAKE_ON_REQ_NORM="$(_validate_wake_on_request "$FLARE_WAKE_ON_REQUEST")"
case "$FLARE_ADVERTISE" in
  0|1) ;;
  *)
    echo "ERROR: Invalid FLARE_ADVERTISE='$FLARE_ADVERTISE' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
case "$SPARK_MALLOC_TRIM" in
  0|1) ;;
  *)
    echo "ERROR: Invalid SPARK_MALLOC_TRIM='$SPARK_MALLOC_TRIM' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
_parse_and_validate_extra_flare_args "${EXTRA_FLARE_ARGS:-}" "$FLARE_LOSSLESS_KV_COMPRESSION"

HAS_DISK_OFFLOAD=0
if [[ -n "$FLARE_PREFIX_CACHE_DISK_ABS" ]] && [[ -z "$FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES" || "$FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES" != "0" ]]; then
  HAS_DISK_OFFLOAD=1
fi
if [[ "$FLARE_LOSSLESS_KV_COMPRESSION" == "cpu" || "$FLARE_LOSSLESS_KV_COMPRESSION" == "gpu" ]]; then
  if (( EXTRA_HAS_POSITIVE_OFFLOAD != 1 && HAS_DISK_OFFLOAD != 1 )) && [[ "$FLARE_PREFIX_CACHE_MEMORY_BYTES" == "0" ]]; then
    echo "ERROR: FLARE_LOSSLESS_KV_COMPRESSION=${FLARE_LOSSLESS_KV_COMPRESSION} requires a positive prefix-cache offload tier (e.g. FLARE_PREFIX_CACHE_MEMORY=8G, FLARE_PREFIX_CACHE_DISK=<nvme-dir>, or --prefix-cache-disk/--prefix-cache-pool in EXTRA_FLARE_ARGS)." >&2
    exit 1
  fi
fi
_warn_if_gb10_uncompressed_prefix_ram

PIN_CPUS="$(_resolve_cpu_affinity)"

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "ERROR: systemd --user session is not reachable (check XDG_RUNTIME_DIR / DBus over SSH)." >&2
  exit 1
fi

# Enforce mutual exclusion with all other GPU engines on shared 128 GB unified memory.
_assert_no_other_engines hyperflare

FLARE_BIN="$(_resolve_flare_bin)"
if [[ ! -x "$FLARE_BIN" ]]; then
  echo "ERROR: flare binary not found at $FLARE_BIN. Run ./scripts/hyperflare-build.sh first." >&2
  exit 1
fi

PACKAGE=""
RECORD_KEY=""
MODE_MANIFEST=""
MODE_MTP_RECORD=""
MODE_CONC_RECORD=""
IS_EXPLICIT_PACKAGE=0
if [[ -n "${FLARE_PACKAGE:-}" ]]; then
  PACKAGE="$(_abs_path "$FLARE_PACKAGE")"
  RECORD_KEY="explicit-package"
  IS_EXPLICIT_PACKAGE=1
else
  _flare_resolve_record_files "$MODEL" "$EXPLICIT_RECORD"
  RECORD_KEY="$RESOLVED_RECORD_KEY"
  PACKAGE="$RESOLVED_CORE_PATH"
  MODE_MANIFEST="$RESOLVED_MANIFEST_PATH"
  MODE_MTP_RECORD="$RESOLVED_MTP_PATH"
  MODE_CONC_RECORD="$RESOLVED_CONC_PATH"
fi

if [[ -z "$PACKAGE" || ! -f "$PACKAGE" ]]; then
  echo "ERROR: No exported core recorded for MODEL=$MODEL (key='$RECORD_KEY' under $FLARE_ROOT)." >&2
  if [[ -n "${RESOLVED_LEGACY_HINT:-}" ]]; then
    echo "       An older pre-manifest legacy record exists at $FLARE_ROOT/core-${RESOLVED_LEGACY_HINT}.path." >&2
    echo "       Re-export to generate a verified manifest, or explicitly select it with: MODEL=$MODEL FLARE_CORE_RECORD=${RESOLVED_LEGACY_HINT} ./scripts/hyperflare-start.sh" >&2
  elif [[ "$MODEL" == "nano" ]]; then
    echo "Run: MODEL=nano FLARE_MODE=$FLARE_MODE ./scripts/hyperflare-export.sh  (include matching export env vars, or set FLARE_CORE_RECORD=<key>)" >&2
  else
    echo "Run: MODEL=glimmer GLIMMER_KV_DTYPE=$GLIMMER_KV_DTYPE ./scripts/hyperflare-export.sh  (include matching export env vars, or set FLARE_CORE_RECORD=<key>)" >&2
  fi
  echo "(Or pass an explicit core path via FLARE_PACKAGE=/path/to/model.safetensors; use FLARE_SERVE_DRAFT_TOKENS=<k> to override drafts at serve time on an existing core.)" >&2
  exit 1
fi

RECORDED_K=""
if [[ -n "$MODE_MTP_RECORD" && -f "$MODE_MTP_RECORD" ]]; then
  RECORDED_K="$(head -n 1 "$MODE_MTP_RECORD" | tr -d '\r\n')"
fi
if [[ -n "$FLARE_SERVE_DRAFT_TOKENS" ]]; then
  DRAFT_TOKENS="$FLARE_SERVE_DRAFT_TOKENS"
elif [[ "$MODEL" == "nano" ]]; then
  if [[ -z "${NANO_FLARE_DRAFT_TOKENS:-}" && -z "${MTP_DRAFT_TOKENS:-}" && -z "${FLARE_PACKAGE:-}" ]] && _is_uint "$RECORDED_K"; then
    DEFAULT_K="$RECORDED_K"
  fi
  DRAFT_TOKENS="${NANO_FLARE_DRAFT_TOKENS:-${MTP_DRAFT_TOKENS:-$DEFAULT_K}}"
else
  if [[ -z "${FLARE_PACKAGE:-}" ]] && _is_uint "$RECORDED_K"; then
    DEFAULT_K="$RECORDED_K"
  fi
  DRAFT_TOKENS="$DEFAULT_K"
fi
if ! _uint_in_range "$DRAFT_TOKENS" 0 64; then
  echo "ERROR: Invalid draft token count '$DRAFT_TOKENS' (expected canonical integer >= 0)." >&2
  exit 1
fi

# Defeat flare run's DGX Spark unified_dedicated auto-cap (C=8) when the core was exported for C>8.
RECORDED_CONC=""
if [[ -n "$MODE_CONC_RECORD" && -f "$MODE_CONC_RECORD" ]]; then
  RECORDED_CONC="$(head -n 1 "$MODE_CONC_RECORD" | tr -d '\r\n')"
fi
if ! _uint_in_range "$RECORDED_CONC" 1 64 && [[ -n "$MODE_MANIFEST" && -f "$MODE_MANIFEST" ]]; then
  RECORDED_CONC="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get("max_concurrency"); print(v if type(v) is int and 1 <= v <= 64 else "")' "$MODE_MANIFEST" 2>/dev/null || true)"
fi
if [[ "$MODEL" == "nano" ]]; then
  EFFECTIVE_SERVE_CONCURRENCY="${NANO_SERVE_MAX_CONCURRENCY:-$FLARE_SERVE_MAX_CONCURRENCY}"
else
  EFFECTIVE_SERVE_CONCURRENCY="${GLIMMER_SERVE_MAX_CONCURRENCY:-$FLARE_SERVE_MAX_CONCURRENCY}"
fi
if [[ -z "$EFFECTIVE_SERVE_CONCURRENCY" && -z "${FLARE_PACKAGE:-}" ]] && _uint_in_range "$RECORDED_CONC" 9 64; then
  EFFECTIVE_SERVE_CONCURRENCY="$RECORDED_CONC"
fi

# Probe supported flare run flags and validate runtime overrides against core metadata BEFORE stopping any live service.
FLARE_PASS_KV_CODEC=""
FLARE_PASS_KV_EXTEND=""
FLARE_PASS_KV_LIMIT=""
FLARE_PASS_PREFIX_MEM=""
FLARE_PASS_PREFIX_DISK=""
FLARE_PASS_PREFIX_DISK_LIMIT=""
FLARE_PASS_PREFIX_DRAIN=""
FLARE_PASS_PREFIX_MAX_AGE=""
FLARE_PASS_SLEEP_IDLE=""
FLARE_PASS_SLEEP_LEVEL=""
FLARE_PASS_WAKE_REQ=""
FLARE_PASS_NO_ADVERTISE=0
if [[ -n "$FLARE_LOSSLESS_KV_COMPRESSION" || -n "$FLARE_KV_CACHE_EXTEND" || -n "$FLARE_KV_CACHE_LIMIT" || -n "$FLARE_PREFIX_CACHE_MEMORY" || -n "$FLARE_PREFIX_CACHE_DISK_ABS" || -n "$FLARE_PREFIX_CACHE_DISK_LIMIT" || -n "$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN" || -n "$FLARE_PREFIX_CACHE_MAX_AGE" || -n "$FLARE_SLEEP_ON_IDLE" || -n "$WAKE_ON_REQ_NORM" || "$FLARE_ADVERTISE" == "0" ]]; then
  FLARE_RUN_HELP="$("$FLARE_BIN" run --help 2>&1 || true)"
  if [[ -n "$FLARE_LOSSLESS_KV_COMPRESSION" ]]; then
    if grep -Fq -- "--lossless-kv-compression" <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_KV_CODEC="$FLARE_LOSSLESS_KV_COMPRESSION"
    elif [[ "$FLARE_LOSSLESS_KV_COMPRESSION" != "off" ]]; then
      echo "ERROR: FLARE_LOSSLESS_KV_COMPRESSION='$FLARE_LOSSLESS_KV_COMPRESSION' requested --lossless-kv-compression, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_KV_CACHE_EXTEND" ]]; then
    if grep -Fq -- "--kv-cache-extend" <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_KV_EXTEND="$FLARE_KV_CACHE_EXTEND"
    else
      echo "ERROR: FLARE_KV_CACHE_EXTEND='$FLARE_KV_CACHE_EXTEND' requested --kv-cache-extend, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_KV_CACHE_LIMIT" ]]; then
    if grep -Fq -- "--kv-cache-limit" <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_KV_LIMIT="$FLARE_KV_CACHE_LIMIT"
    else
      echo "ERROR: FLARE_KV_CACHE_LIMIT='$FLARE_KV_CACHE_LIMIT' requested --kv-cache-limit, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_PREFIX_CACHE_MEMORY" ]]; then
    if grep -Fq -- "--prefix-cache-memory" <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_PREFIX_MEM="$FLARE_PREFIX_CACHE_MEMORY"
    else
      echo "ERROR: FLARE_PREFIX_CACHE_MEMORY='$FLARE_PREFIX_CACHE_MEMORY' requested --prefix-cache-memory, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_PREFIX_CACHE_DISK_ABS" ]]; then
    if grep -Eq -- '(^|[[:space:]])--prefix-cache-disk([[:space:]=]|$)' <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_PREFIX_DISK="$FLARE_PREFIX_CACHE_DISK_ABS"
    else
      echo "ERROR: FLARE_PREFIX_CACHE_DISK='$FLARE_PREFIX_CACHE_DISK' requested --prefix-cache-disk, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_PREFIX_CACHE_DISK_LIMIT" ]]; then
    if grep -Eq -- '(^|[[:space:]])--prefix-cache-disk-limit([[:space:]=]|$)' <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_PREFIX_DISK_LIMIT="$FLARE_PREFIX_CACHE_DISK_LIMIT"
    else
      echo "ERROR: FLARE_PREFIX_CACHE_DISK_LIMIT='$FLARE_PREFIX_CACHE_DISK_LIMIT' requested --prefix-cache-disk-limit, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN" ]]; then
    if grep -Eq -- '(^|[[:space:]])--prefix-cache-drain-on-shutdown([[:space:]=[]|$)' <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_PREFIX_DRAIN="$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN"
    else
      echo "ERROR: FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN='$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN' requested --prefix-cache-drain-on-shutdown, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_PREFIX_CACHE_MAX_AGE" ]]; then
    if grep -Eq -- '(^|[[:space:]])--prefix-cache-max-age([[:space:]=]|$)' <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_PREFIX_MAX_AGE="$FLARE_PREFIX_CACHE_MAX_AGE"
    else
      echo "ERROR: FLARE_PREFIX_CACHE_MAX_AGE='$FLARE_PREFIX_CACHE_MAX_AGE' requested --prefix-cache-max-age, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$FLARE_SLEEP_ON_IDLE" ]]; then
    if grep -Eq -- '(^|[[:space:]])--sleep-on-idle([[:space:]=]|$)' <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_SLEEP_IDLE="$FLARE_SLEEP_ON_IDLE"
      if [[ "$FLARE_SLEEP_ON_IDLE_ACTIVE" == "1" ]] && _is_gb10_host && grep -Eq -- '(^|[[:space:]])--sleep-on-idle-level([[:space:]=]|$)' <<< "$FLARE_RUN_HELP"; then
        # Integrated/UMA GPUs (GB10) reject Level 1 host-RAM sleep; Level 2 unmaps VMM physical pages while retaining graphs.
        FLARE_PASS_SLEEP_LEVEL="2"
      fi
    else
      echo "ERROR: FLARE_SLEEP_ON_IDLE='$FLARE_SLEEP_ON_IDLE' requested --sleep-on-idle, but installed flare does not support it." >&2
      exit 1
    fi
  fi
  if [[ -n "$WAKE_ON_REQ_NORM" ]]; then
    local_wake_flag="--wake-on-request"
    if [[ "$WAKE_ON_REQ_NORM" == "0" ]]; then
      local_wake_flag="--no-wake-on-request"
    fi
    if grep -Eq -- "(^|[[:space:]])${local_wake_flag}([[:space:]]|$)" <<< "$FLARE_RUN_HELP"; then
      FLARE_PASS_WAKE_REQ="$local_wake_flag"
    else
      echo "ERROR: FLARE_WAKE_ON_REQUEST='$FLARE_WAKE_ON_REQUEST' requested ${local_wake_flag}, but installed flare does not support it." >&2
      exit 1
    fi
    unset local_wake_flag
  fi
  if [[ "$FLARE_ADVERTISE" == "0" ]] && grep -Eq -- '(^|[[:space:]])--no-advertise([[:space:]]|$)' <<< "$FLARE_RUN_HELP"; then
    FLARE_PASS_NO_ADVERTISE=1
  fi
fi

_validate_runtime_core_compat \
  "$FLARE_BIN" "$PACKAGE" "$MODE_MANIFEST" "$RECORDED_CONC" "$RECORDED_K" "$MODEL" \
  "$EFFECTIVE_SERVE_CONCURRENCY" "$DRAFT_TOKENS" "$FLARE_MTP_ADAPTIVE_VERIFICATION" "$FLARE_PASS_KV_CODEC" "$IS_EXPLICIT_PACKAGE" "$RECORD_KEY"

# Validate local-development publisher fingerprint matching inspected signer BEFORE stopping live services.
DEV_FP=""
DEV_NS="local-development"
DEV_PUB_JSON="$HOME/.config/flare/development-publisher.json"
if [[ -f "$DEV_PUB_JSON" ]]; then
  DEV_META="$(_resolve_dev_publisher_fp "$DEV_PUB_JSON" "$VALIDATED_SIGNER_FP" "$VALIDATED_SIGNER_NS")"
  if [[ -n "$DEV_META" ]]; then
    IFS=$'\t' read -r DEV_FP DEV_NS <<< "$DEV_META"
  fi
fi

# Prepare disk prefix cache directory BEFORE stopping any running service so unwritable paths fail closed.
if [[ -n "$FLARE_PASS_PREFIX_DISK" ]]; then
  if ! mkdir -p "$FLARE_PASS_PREFIX_DISK"; then
    echo "ERROR: Failed to create FLARE_PREFIX_CACHE_DISK directory '$FLARE_PASS_PREFIX_DISK'." >&2
    exit 1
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
if [[ -n "$FLARE_PASS_KV_LIMIT" ]]; then
  CMD+=(--kv-cache-limit "$FLARE_PASS_KV_LIMIT")
fi
if [[ -n "$FLARE_PASS_PREFIX_MEM" ]]; then
  CMD+=(--prefix-cache-memory "$FLARE_PASS_PREFIX_MEM")
fi
if [[ -n "$FLARE_PASS_PREFIX_DISK" ]]; then
  CMD+=(--prefix-cache-disk "$FLARE_PASS_PREFIX_DISK")
fi
if [[ -n "$FLARE_PASS_PREFIX_DISK_LIMIT" ]]; then
  CMD+=(--prefix-cache-disk-limit "$FLARE_PASS_PREFIX_DISK_LIMIT")
fi
if [[ -n "$FLARE_PASS_PREFIX_DRAIN" ]]; then
  # Upstream cli.rs:1866 sets require_equals = true for --prefix-cache-drain-on-shutdown.
  CMD+=("--prefix-cache-drain-on-shutdown=${FLARE_PASS_PREFIX_DRAIN}")
fi
if [[ -n "$FLARE_PASS_PREFIX_MAX_AGE" ]]; then
  CMD+=(--prefix-cache-max-age "$FLARE_PASS_PREFIX_MAX_AGE")
fi
if [[ -n "$FLARE_PASS_SLEEP_IDLE" ]]; then
  CMD+=(--sleep-on-idle "$FLARE_PASS_SLEEP_IDLE")
fi
if [[ -n "$FLARE_PASS_SLEEP_LEVEL" ]]; then
  CMD+=(--sleep-on-idle-level "$FLARE_PASS_SLEEP_LEVEL")
fi
if [[ -n "$FLARE_PASS_WAKE_REQ" ]]; then
  CMD+=("$FLARE_PASS_WAKE_REQ")
fi
if (( FLARE_PASS_NO_ADVERTISE == 1 )); then
  CMD+=(--no-advertise)
fi

if [[ -n "$DEV_FP" ]]; then
  CMD+=(--dangerously-approve-key "$DEV_FP" --dangerously-accept-publisher "$DEV_NS")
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

if (( ${#EXTRA_ARGS_ARR[@]} > 0 )); then
  CMD+=("${EXTRA_ARGS_ARR[@]}")
fi

SYSTEMD_PROPS=(
  --property=LimitMEMLOCK=infinity
  --property=UnsetEnvironment=CUDA_DEVICE_MAX_CONNECTIONS
  --setenv="HOME=$HOME"
)
if [[ "$SPARK_MALLOC_TRIM" == "1" ]]; then
  SYSTEMD_PROPS+=(
    --setenv=MALLOC_ARENA_MAX=4
    --setenv=MALLOC_MMAP_THRESHOLD_=65536
    --setenv=MALLOC_TRIM_THRESHOLD_=65536
  )
fi
if [[ -n "$PIN_CPUS" ]]; then
  SYSTEMD_PROPS+=(--property="CPUAffinity=$PIN_CPUS")
fi

echo "Starting HyperFlare (${FLARE_SERVICE}.service)..."
echo "  Model:   $MODEL ($RECORD_KEY) -> $SERVED_MODEL_NAME"
echo "  Package: $PACKAGE"
echo "  Config:  drafts=$DRAFT_TOKENS, mem=${FLARE_MEMORY_LIMIT:-auto(greedy)}, kv_limit=${FLARE_PASS_KV_LIMIT:-auto}, policy=$FLARE_SCHEDULER_POLICY, serve_concurrency=${EFFECTIVE_SERVE_CONCURRENCY:-auto}, adaptive_verify=$FLARE_MTP_ADAPTIVE_VERIFICATION, kv_codec=${FLARE_PASS_KV_CODEC:-default}, prefix_mem=${FLARE_PASS_PREFIX_MEM:-default}, prefix_disk=${FLARE_PASS_PREFIX_DISK:-off}, sleep=${FLARE_PASS_SLEEP_IDLE:-off}${FLARE_PASS_SLEEP_LEVEL:+(L$FLARE_PASS_SLEEP_LEVEL)}, cpu_pin=${PIN_CPUS:-off}"
echo "  Listen:  http://${HOST}:${PORT}/v1"

systemd-run --user --unit="$FLARE_SERVICE" --collect \
  "${SYSTEMD_PROPS[@]}" \
  "${CMD[@]}" >/dev/null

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
  if _curl_with_auth -fsS --max-time 5 "http://${PROBE_HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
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
