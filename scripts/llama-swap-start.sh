#!/usr/bin/env bash
# Start llama-swap on :8000/v1 to automatically hot-swap between exported HyperFlare cores
# (nemochonk-nano <-> muse-glimmer-1.5) in ~8-10s whenever a client selects a different model.
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

LLAMA_SWAP_BIN="${LLAMA_SWAP_BIN:-$(command -v llama-swap 2>/dev/null || printf '%s' "$HOME/.local/bin/llama-swap")}"
if [[ ! -x "$LLAMA_SWAP_BIN" ]]; then
  echo "ERROR: llama-swap binary not found at $LLAMA_SWAP_BIN." >&2
  echo "Install it first with: ./scripts/llama-swap-install.sh" >&2
  exit 1
fi

FLARE_BIN="$(_resolve_flare_bin)"
if [[ ! -x "$FLARE_BIN" ]]; then
  echo "ERROR: flare binary not found at $FLARE_BIN. Run ./scripts/hyperflare-build.sh first." >&2
  exit 1
fi

if [[ -n "$FLARE_CORE_RECORD" ]]; then
  echo "ERROR: Global FLARE_CORE_RECORD='$FLARE_CORE_RECORD' is ambiguous in llama-swap-start.sh (serves Nano and Glimmer independently)." >&2
  echo "       Use NANO_CORE_RECORD=<key> and/or GLIMMER_CORE_RECORD=<key> instead." >&2
  exit 1
fi
if [[ -n "$FLARE_SERVE_DRAFT_TOKENS" ]]; then
  echo "ERROR: Global FLARE_SERVE_DRAFT_TOKENS='$FLARE_SERVE_DRAFT_TOKENS' is ambiguous in llama-swap-start.sh (Nano and Glimmer have independent draft graphs)." >&2
  echo "       Use NANO_SERVE_DRAFT_TOKENS=<k> and/or GLIMMER_SERVE_DRAFT_TOKENS=<k> instead." >&2
  exit 1
fi

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "ERROR: systemd --user session is not reachable (check XDG_RUNTIME_DIR / DBus over SSH)." >&2
  exit 1
fi

# Enforce mutual exclusion with all other GPU engines on shared 128 GB unified memory.
_assert_no_other_engines llama-swap

PIN_CPUS="$(_resolve_cpu_affinity)"

# Resolve exported HyperFlare cores & recorded speculative draft counts.
_read_record() {
  local f="$1"
  if [[ -f "$f" ]]; then
    head -n 1 "$f" | tr -d '\r\n'
  fi
}

_flare_resolve_record_files nano "$NANO_CORE_RECORD"
NANO_KEY="$RESOLVED_RECORD_KEY"
NANO_CORE="$RESOLVED_CORE_PATH"
NANO_MANIFEST="$RESOLVED_MANIFEST_PATH"
NANO_DEFAULT_K="$(_nano_export_draft_tokens)"
NANO_REC_K="$(_read_record "$RESOLVED_MTP_PATH")"
if _is_uint "$NANO_REC_K"; then
  NANO_K="$NANO_REC_K"
else
  NANO_K="$NANO_DEFAULT_K"
fi
NANO_REC_CONC="$(_read_record "$RESOLVED_CONC_PATH")"
if ! _uint_in_range "$NANO_REC_CONC" 1 64 && [[ -n "$NANO_MANIFEST" && -f "$NANO_MANIFEST" ]]; then
  NANO_REC_CONC="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get("max_concurrency"); print(v if type(v) is int and 1 <= v <= 64 else "")' "$NANO_MANIFEST" 2>/dev/null || true)"
fi
if [[ -n "$NANO_CORE_RECORD" && -z "$NANO_CORE" ]]; then
  echo "ERROR: Explicit NANO_CORE_RECORD='$NANO_CORE_RECORD' was not found under $FLARE_ROOT." >&2
  exit 1
fi

_flare_resolve_record_files glimmer "$GLIMMER_CORE_RECORD"
GLIMMER_KEY="$RESOLVED_RECORD_KEY"
GLIMMER_CORE="$RESOLVED_CORE_PATH"
GLIMMER_MANIFEST="$RESOLVED_MANIFEST_PATH"
GLIMMER_DEFAULT_K="$(_glimmer_export_draft_tokens)"
GLIMMER_REC_K="$(_read_record "$RESOLVED_MTP_PATH")"
if _is_uint "$GLIMMER_REC_K"; then
  GLIMMER_K="$GLIMMER_REC_K"
else
  GLIMMER_K="$GLIMMER_DEFAULT_K"
fi
GLIMMER_REC_CONC="$(_read_record "$RESOLVED_CONC_PATH")"
if ! _uint_in_range "$GLIMMER_REC_CONC" 1 64 && [[ -n "$GLIMMER_MANIFEST" && -f "$GLIMMER_MANIFEST" ]]; then
  GLIMMER_REC_CONC="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get("max_concurrency"); print(v if type(v) is int and 1 <= v <= 64 else "")' "$GLIMMER_MANIFEST" 2>/dev/null || true)"
fi
if [[ -n "$GLIMMER_CORE_RECORD" && -z "$GLIMMER_CORE" ]]; then
  echo "ERROR: Explicit GLIMMER_CORE_RECORD='$GLIMMER_CORE_RECORD' was not found under $FLARE_ROOT." >&2
  exit 1
fi

if [[ -z "$NANO_CORE" && -z "$GLIMMER_CORE" ]]; then
  echo "ERROR: No exported HyperFlare cores found under $FLARE_ROOT." >&2
  echo "Export at least one model first:" >&2
  echo "  MODEL=nano    ./scripts/hyperflare-export.sh" >&2
  echo "  MODEL=glimmer ./scripts/hyperflare-export.sh" >&2
  exit 1
fi

if [[ -z "$NANO_CORE" ]]; then
  echo "[WARN] Nano core ($NANO_KEY) not exported yet — llama-swap will advertise only $GLIMMER_SERVED_NAME."
  echo "       Export Nano anytime with: MODEL=nano ./scripts/hyperflare-export.sh  then re-run ./scripts/llama-swap-start.sh"
fi
if [[ -z "$GLIMMER_CORE" ]]; then
  echo "[WARN] Glimmer core ($GLIMMER_KEY) not exported yet — llama-swap will advertise only $NANO_SERVED_NAME."
  echo "       Export Glimmer anytime with: MODEL=glimmer ./scripts/hyperflare-export.sh  then re-run ./scripts/llama-swap-start.sh"
fi

# Resolve preload model ID
PRELOAD_ID=""
case "$LLAMA_SWAP_PRELOAD" in
  nano)
    if [[ -n "$NANO_CORE" ]]; then PRELOAD_ID="$NANO_SERVED_NAME"; elif [[ -n "$GLIMMER_CORE" ]]; then PRELOAD_ID="$GLIMMER_SERVED_NAME"; fi
    ;;
  glimmer)
    if [[ -n "$GLIMMER_CORE" ]]; then PRELOAD_ID="$GLIMMER_SERVED_NAME"; elif [[ -n "$NANO_CORE" ]]; then PRELOAD_ID="$NANO_SERVED_NAME"; fi
    ;;
  none|"")
    PRELOAD_ID=""
    ;;
  *)
    echo "ERROR: Unknown LLAMA_SWAP_PRELOAD='$LLAMA_SWAP_PRELOAD' (expected nano, glimmer, or none)." >&2
    exit 1
    ;;
esac

# Validate serve-time config before stopping any running services.
if [[ -z "${HOST//[[:space:]]/}" ]] || [[ "$HOST" == *$'\n'* || "$HOST" == *$'\r'* ]]; then
  echo "ERROR: Invalid HOST='$HOST' for llama-swap." >&2
  exit 1
fi
if ! _uint_in_range "$PORT" 1 65535; then
  echo "ERROR: Invalid PORT='$PORT' (expected canonical integer 1..65535)." >&2
  exit 1
fi
if [[ -n "$NANO_CORE" ]]; then
  _validate_served_model_name "$NANO_SERVED_NAME" "NANO_SERVED_NAME"
fi
if [[ -n "$GLIMMER_CORE" ]]; then
  _validate_served_model_name "$GLIMMER_SERVED_NAME" "GLIMMER_SERVED_NAME"
fi
if [[ -n "$NANO_CORE" && -n "$GLIMMER_CORE" && "$NANO_SERVED_NAME" == "$GLIMMER_SERVED_NAME" ]]; then
  echo "ERROR: NANO_SERVED_NAME and GLIMMER_SERVED_NAME must be distinct in llama-swap-start.sh (both are '$NANO_SERVED_NAME')." >&2
  exit 1
fi
_validate_api_key "$API_KEY"
_validate_memory_limit "$FLARE_MEMORY_LIMIT"
if ! _uint_in_range "$LLAMA_SWAP_START_PORT" 1024 65000; then
  echo "ERROR: Invalid LLAMA_SWAP_START_PORT='$LLAMA_SWAP_START_PORT' (expected canonical integer 1024..65000)." >&2
  exit 1
fi
if ! _uint_in_range "$LLAMA_SWAP_TTL" 0 8640000; then
  echo "ERROR: Invalid LLAMA_SWAP_TTL='$LLAMA_SWAP_TTL' (expected canonical non-negative integer seconds)." >&2
  exit 1
fi
if [[ -n "$LLAMA_SWAP_CONCURRENCY_LIMIT" ]] && ! _uint_in_range "$LLAMA_SWAP_CONCURRENCY_LIMIT" 1 1024; then
  echo "ERROR: Invalid LLAMA_SWAP_CONCURRENCY_LIMIT='$LLAMA_SWAP_CONCURRENCY_LIMIT' (expected canonical integer 1..1024)." >&2
  exit 1
fi
case "$LLAMA_SWAP_PERF_MONITOR" in
  0|1) ;;
  *)
    echo "ERROR: Invalid LLAMA_SWAP_PERF_MONITOR='$LLAMA_SWAP_PERF_MONITOR' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
if ! _uint_in_range "$LLAMA_SWAP_CAPTURE_BUFFER" 0 1024; then
  echo "ERROR: Invalid LLAMA_SWAP_CAPTURE_BUFFER='$LLAMA_SWAP_CAPTURE_BUFFER' (expected canonical integer 0..1024 MB)." >&2
  exit 1
fi
case "$LLAMA_SWAP_SEND_LOADING_STATE" in
  0|1) ;;
  *)
    echo "ERROR: Invalid LLAMA_SWAP_SEND_LOADING_STATE='$LLAMA_SWAP_SEND_LOADING_STATE' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
if [[ -n "$LLAMA_SWAP_UNLOAD_TIMEOUT" ]] && ! _uint_in_range "$LLAMA_SWAP_UNLOAD_TIMEOUT" 5 3600; then
  echo "ERROR: Invalid LLAMA_SWAP_UNLOAD_TIMEOUT='$LLAMA_SWAP_UNLOAD_TIMEOUT' (expected canonical integer 5..3600 seconds)." >&2
  exit 1
fi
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
for _dvar in NANO_SERVE_DRAFT_TOKENS GLIMMER_SERVE_DRAFT_TOKENS; do
  _dval="${!_dvar:-}"
  if [[ -n "$_dval" ]] && ! _uint_in_range "$_dval" 0 64; then
    echo "ERROR: Invalid ${_dvar}='${_dval}' (expected canonical integer >= 0)." >&2
    exit 1
  fi
done
unset _dvar _dval
if [[ -n "$NANO_SERVE_DRAFT_TOKENS" ]]; then
  NANO_K="$NANO_SERVE_DRAFT_TOKENS"
fi
if [[ -n "$GLIMMER_SERVE_DRAFT_TOKENS" ]]; then
  GLIMMER_K="$GLIMMER_SERVE_DRAFT_TOKENS"
fi
case "$FLARE_LOSSLESS_KV_COMPRESSION" in
  ""|off|cpu|gpu) ;;
  *)
    echo "ERROR: Unknown FLARE_LOSSLESS_KV_COMPRESSION='$FLARE_LOSSLESS_KV_COMPRESSION' (expected empty, off, cpu, or gpu)." >&2
    exit 1
    ;;
esac
_validate_kv_cache_extend "$FLARE_KV_CACHE_EXTEND"
_validate_kv_cache_limit "$FLARE_KV_CACHE_LIMIT"
_validate_prefix_cache_memory "$FLARE_PREFIX_CACHE_MEMORY"
_validate_prefix_cache_disk "$FLARE_PREFIX_CACHE_DISK"
_validate_prefix_cache_disk_limit "$FLARE_PREFIX_CACHE_DISK_LIMIT"
_validate_drain_on_shutdown "$FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN"
_validate_max_age "$FLARE_PREFIX_CACHE_MAX_AGE"
_validate_sleep_on_idle "$FLARE_SLEEP_ON_IDLE"
WAKE_ON_REQ_NORM="$(_validate_wake_on_request "$FLARE_WAKE_ON_REQUEST")"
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

# Compute graceful unloadTimeout so NVMe prefix-cache drain on swap isn't killed early.
EFFECTIVE_UNLOAD_TIMEOUT="${LLAMA_SWAP_UNLOAD_TIMEOUT:-30}"
if [[ -z "$LLAMA_SWAP_UNLOAD_TIMEOUT" && -n "$FLARE_PREFIX_DRAIN_SECONDS" ]]; then
  if [[ "$FLARE_PREFIX_DRAIN_SECONDS" == "-1" ]]; then
    EFFECTIVE_UNLOAD_TIMEOUT=120
  elif (( FLARE_PREFIX_DRAIN_SECONDS > 0 )); then
    _auto_unload=$(( FLARE_PREFIX_DRAIN_SECONDS + 15 ))
    if (( _auto_unload > 3600 )); then _auto_unload=3600; fi
    if (( _auto_unload > EFFECTIVE_UNLOAD_TIMEOUT )); then
      EFFECTIVE_UNLOAD_TIMEOUT="$_auto_unload"
    fi
    unset _auto_unload
  fi
elif [[ -n "$LLAMA_SWAP_UNLOAD_TIMEOUT" && -n "$FLARE_PREFIX_DRAIN_SECONDS" ]]; then
  if [[ "$FLARE_PREFIX_DRAIN_SECONDS" == "-1" ]]; then
    echo "[WARN] Explicit LLAMA_SWAP_UNLOAD_TIMEOUT=${EFFECTIVE_UNLOAD_TIMEOUT}s may interrupt unbounded FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN=on during model swaps." >&2
  elif (( FLARE_PREFIX_DRAIN_SECONDS > 0 && EFFECTIVE_UNLOAD_TIMEOUT < FLARE_PREFIX_DRAIN_SECONDS )); then
    echo "[WARN] Explicit LLAMA_SWAP_UNLOAD_TIMEOUT=${EFFECTIVE_UNLOAD_TIMEOUT}s is shorter than FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN (${FLARE_PREFIX_DRAIN_SECONDS}s) and may kill shutdown drain early." >&2
  fi
fi

# Probe supported flare run flags once before generating llama-swap.yaml (and before stopping live services).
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

# Resolve per-model effective serve concurrency and validate runtime compatibility BEFORE stopping live services.
NANO_EFF_CONC="${NANO_SERVE_MAX_CONCURRENCY:-$FLARE_SERVE_MAX_CONCURRENCY}"
if [[ -z "$NANO_EFF_CONC" ]] && _uint_in_range "$NANO_REC_CONC" 9 64; then
  NANO_EFF_CONC="$NANO_REC_CONC"
fi
GLIMMER_EFF_CONC="${GLIMMER_SERVE_MAX_CONCURRENCY:-$FLARE_SERVE_MAX_CONCURRENCY}"
if [[ -z "$GLIMMER_EFF_CONC" ]] && _uint_in_range "$GLIMMER_REC_CONC" 9 64; then
  GLIMMER_EFF_CONC="$GLIMMER_REC_CONC"
fi

DEV_PUB_JSON="$HOME/.config/flare/development-publisher.json"
NANO_DEV_FP=""
NANO_DEV_NS="local-development"
GLIMMER_DEV_FP=""
GLIMMER_DEV_NS="local-development"

if [[ -n "$NANO_CORE" ]]; then
  _validate_runtime_core_compat \
    "$FLARE_BIN" "$NANO_CORE" "$NANO_MANIFEST" "$NANO_REC_CONC" "$NANO_REC_K" "nano" \
    "$NANO_EFF_CONC" "$NANO_K" "$FLARE_MTP_ADAPTIVE_VERIFICATION" "$FLARE_PASS_KV_CODEC" "0" "$NANO_KEY"
  if [[ -f "$DEV_PUB_JSON" ]]; then
    _dev_meta="$(_resolve_dev_publisher_fp "$DEV_PUB_JSON" "$VALIDATED_SIGNER_FP" "$VALIDATED_SIGNER_NS")"
    if [[ -n "$_dev_meta" ]]; then
      IFS=$'\t' read -r NANO_DEV_FP NANO_DEV_NS <<< "$_dev_meta"
    fi
  fi
fi
if [[ -n "$GLIMMER_CORE" ]]; then
  _validate_runtime_core_compat \
    "$FLARE_BIN" "$GLIMMER_CORE" "$GLIMMER_MANIFEST" "$GLIMMER_REC_CONC" "$GLIMMER_REC_K" "glimmer" \
    "$GLIMMER_EFF_CONC" "$GLIMMER_K" "$FLARE_MTP_ADAPTIVE_VERIFICATION" "$FLARE_PASS_KV_CODEC" "0" "$GLIMMER_KEY"
  if [[ -f "$DEV_PUB_JSON" ]]; then
    _dev_meta="$(_resolve_dev_publisher_fp "$DEV_PUB_JSON" "$VALIDATED_SIGNER_FP" "$VALIDATED_SIGNER_NS")"
    if [[ -n "$_dev_meta" ]]; then
      IFS=$'\t' read -r GLIMMER_DEV_FP GLIMMER_DEV_NS <<< "$_dev_meta"
    fi
  fi
fi
unset _dev_meta

mkdir -p "$FLARE_ROOT"
LLAMA_SWAP_CONFIG="$FLARE_ROOT/llama-swap.yaml"
LLAMA_SWAP_TMP="$FLARE_ROOT/.llama-swap.yaml.tmp.$$"
LLAMA_SWAP_ENV_FILE="$FLARE_ROOT/.llama-swap.env"
CLEANUP_ENV=0
trap 'rm -f "$LLAMA_SWAP_TMP"; if [[ "$CLEANUP_ENV" == "1" ]]; then rm -f "$LLAMA_SWAP_ENV_FILE"; fi' EXIT

# Generate & validate llama-swap.yaml BEFORE stopping any running services (never embeds API_KEY directly; uses ${env.LLAMA_SWAP_API_KEY})
FLARE_BIN="$FLARE_BIN" \
FLARE_SCHEDULER_POLICY="$FLARE_SCHEDULER_POLICY" \
FLARE_MEMORY_LIMIT="$FLARE_MEMORY_LIMIT" \
FLARE_SERVE_MAX_CONCURRENCY="$FLARE_SERVE_MAX_CONCURRENCY" \
FLARE_MTP_ADAPTIVE_VERIFICATION="$FLARE_MTP_ADAPTIVE_VERIFICATION" \
FLARE_PASS_KV_CODEC="$FLARE_PASS_KV_CODEC" \
FLARE_PASS_KV_EXTEND="$FLARE_PASS_KV_EXTEND" \
FLARE_PASS_KV_LIMIT="$FLARE_PASS_KV_LIMIT" \
FLARE_PASS_PREFIX_MEM="$FLARE_PASS_PREFIX_MEM" \
FLARE_PASS_PREFIX_DISK="$FLARE_PASS_PREFIX_DISK" \
FLARE_PASS_PREFIX_DISK_LIMIT="$FLARE_PASS_PREFIX_DISK_LIMIT" \
FLARE_PASS_PREFIX_DRAIN="$FLARE_PASS_PREFIX_DRAIN" \
FLARE_PASS_PREFIX_MAX_AGE="$FLARE_PASS_PREFIX_MAX_AGE" \
FLARE_PASS_SLEEP_IDLE="$FLARE_PASS_SLEEP_IDLE" \
FLARE_PASS_SLEEP_LEVEL="$FLARE_PASS_SLEEP_LEVEL" \
FLARE_PASS_WAKE_REQ="$FLARE_PASS_WAKE_REQ" \
FLARE_PASS_NO_ADVERTISE="$FLARE_PASS_NO_ADVERTISE" \
FLARE_LANGUAGE_MODEL_ONLY="$FLARE_LANGUAGE_MODEL_ONLY" \
NANO_DEV_FP="$NANO_DEV_FP" \
NANO_DEV_NS="$NANO_DEV_NS" \
GLIMMER_DEV_FP="$GLIMMER_DEV_FP" \
GLIMMER_DEV_NS="$GLIMMER_DEV_NS" \
EXTRA_FLARE_ARGS="${EXTRA_FLARE_ARGS:-}" \
LLAMA_SWAP_START_PORT="$LLAMA_SWAP_START_PORT" \
LLAMA_SWAP_TTL="$LLAMA_SWAP_TTL" \
LLAMA_SWAP_CONCURRENCY_LIMIT="$LLAMA_SWAP_CONCURRENCY_LIMIT" \
LLAMA_SWAP_PERF_MONITOR="$LLAMA_SWAP_PERF_MONITOR" \
LLAMA_SWAP_CAPTURE_BUFFER="$LLAMA_SWAP_CAPTURE_BUFFER" \
LLAMA_SWAP_SEND_LOADING_STATE="$LLAMA_SWAP_SEND_LOADING_STATE" \
EFFECTIVE_UNLOAD_TIMEOUT="$EFFECTIVE_UNLOAD_TIMEOUT" \
HAS_API_KEY="$([[ -n "$API_KEY" ]] && echo 1 || echo 0)" \
PRELOAD_ID="$PRELOAD_ID" \
NANO_KEY="$NANO_KEY" \
NANO_CORE="$NANO_CORE" \
NANO_MANIFEST="$NANO_MANIFEST" \
NANO_SERVED_NAME="$NANO_SERVED_NAME" \
NANO_K="$NANO_K" \
NANO_EFF_CONC="$NANO_EFF_CONC" \
NANO_REC_CONC="$NANO_REC_CONC" \
GLIMMER_KEY="$GLIMMER_KEY" \
GLIMMER_CORE="$GLIMMER_CORE" \
GLIMMER_MANIFEST="$GLIMMER_MANIFEST" \
GLIMMER_SERVED_NAME="$GLIMMER_SERVED_NAME" \
GLIMMER_K="$GLIMMER_K" \
GLIMMER_EFF_CONC="$GLIMMER_EFF_CONC" \
GLIMMER_REC_CONC="$GLIMMER_REC_CONC" \
python3 - "$LLAMA_SWAP_TMP" <<'PYEOF'
import json, os, shlex, sys

out_path = sys.argv[1]
flare_bin = os.environ["FLARE_BIN"]
policy = os.environ["FLARE_SCHEDULER_POLICY"]
mem_limit = os.environ.get("FLARE_MEMORY_LIMIT", "")
adaptive_mode = os.environ.get("FLARE_MTP_ADAPTIVE_VERIFICATION", "auto")
kv_codec = os.environ.get("FLARE_PASS_KV_CODEC", "")
kv_extend = os.environ.get("FLARE_PASS_KV_EXTEND", "")
kv_limit = os.environ.get("FLARE_PASS_KV_LIMIT", "")
prefix_mem = os.environ.get("FLARE_PASS_PREFIX_MEM", "")
prefix_disk = os.environ.get("FLARE_PASS_PREFIX_DISK", "")
prefix_disk_limit = os.environ.get("FLARE_PASS_PREFIX_DISK_LIMIT", "")
prefix_drain = os.environ.get("FLARE_PASS_PREFIX_DRAIN", "")
prefix_max_age = os.environ.get("FLARE_PASS_PREFIX_MAX_AGE", "")
sleep_idle = os.environ.get("FLARE_PASS_SLEEP_IDLE", "")
sleep_level = os.environ.get("FLARE_PASS_SLEEP_LEVEL", "")
wake_req = os.environ.get("FLARE_PASS_WAKE_REQ", "")
no_advertise = os.environ.get("FLARE_PASS_NO_ADVERTISE") == "1"
text_only = os.environ.get("FLARE_LANGUAGE_MODEL_ONLY", "0") == "1"
extra_args = shlex.split(os.environ.get("EXTRA_FLARE_ARGS", "")) if os.environ.get("EXTRA_FLARE_ARGS") else []
start_port = int(os.environ["LLAMA_SWAP_START_PORT"])
global_ttl = int(os.environ["LLAMA_SWAP_TTL"])
explicit_conc_limit = os.environ.get("LLAMA_SWAP_CONCURRENCY_LIMIT", "")
perf_monitor = os.environ.get("LLAMA_SWAP_PERF_MONITOR", "0") == "1"
capture_buffer = int(os.environ.get("LLAMA_SWAP_CAPTURE_BUFFER", "0"))
send_loading = os.environ.get("LLAMA_SWAP_SEND_LOADING_STATE", "0") == "1"
unload_timeout = int(os.environ.get("EFFECTIVE_UNLOAD_TIMEOUT", "30"))
has_api_key = os.environ.get("HAS_API_KEY") == "1"
preload_id = os.environ.get("PRELOAD_ID", "")

def load_manifest(path):
    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}

def resolve_concurrency_limit(eff_conc, rec_conc, manifest):
    if explicit_conc_limit:
        return int(explicit_conc_limit)
    for cand in (eff_conc, rec_conc):
        if cand and cand.isdigit() and int(cand) > 0:
            return max(10, int(cand))
    mc = manifest.get("max_concurrency") if isinstance(manifest, dict) else None
    if type(mc) is int and mc > 0:
        return max(10, mc)
    return 10

def reject_llama_swap_macros(label, value):
    if "${" in (value or ""):
        sys.stderr.write(
            f"ERROR: {label} must not contain '${{' macro syntax (llama-swap expands ${{env.*}} macros across raw YAML before decoding).\n"
        )
        sys.exit(1)

reject_llama_swap_macros("FLARE_BIN", flare_bin)
for _lbl, _val in (
    ("FLARE_PREFIX_CACHE_DISK", prefix_disk),
    ("FLARE_PREFIX_CACHE_DISK_LIMIT", prefix_disk_limit),
    ("FLARE_PREFIX_CACHE_MEMORY", prefix_mem),
    ("FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN", prefix_drain),
    ("FLARE_PREFIX_CACHE_MAX_AGE", prefix_max_age),
    ("FLARE_KV_CACHE_LIMIT", kv_limit),
    ("FLARE_KV_CACHE_EXTEND", kv_extend),
    ("FLARE_SLEEP_ON_IDLE", sleep_idle),
    ("FLARE_MEMORY_LIMIT", mem_limit),
):
    reject_llama_swap_macros(_lbl, _val)
for _ea in extra_args:
    reject_llama_swap_macros("EXTRA_FLARE_ARGS", _ea)

def build_cmd(core_path, served_name, drafts, eff_conc, dev_fp, dev_ns):
    reject_llama_swap_macros("core path", core_path)
    reject_llama_swap_macros("served model name", served_name)
    reject_llama_swap_macros("publisher fingerprint", dev_fp)
    reject_llama_swap_macros("publisher namespace", dev_ns)
    parts = [
        flare_bin, "run", core_path,
        "--offline",
        "--gpus", "0",
        "--host", "127.0.0.1",
        "--port", "${PORT}",
        "--served-model-name", served_name,
        "--scheduler-policy", policy,
        "--mtp-draft-tokens", str(drafts),
    ]
    if eff_conc:
        parts.extend(["--max-concurrency", eff_conc])
    if adaptive_mode in ("1", "on"):
        parts.append("--mtp-adaptive-verification")
    elif adaptive_mode in ("0", "off"):
        parts.append("--no-mtp-adaptive-verification")
    if kv_codec:
        parts.extend(["--lossless-kv-compression", kv_codec])
    if kv_extend:
        parts.extend(["--kv-cache-extend", kv_extend])
    if kv_limit:
        parts.extend(["--kv-cache-limit", kv_limit])
    if prefix_mem:
        parts.extend(["--prefix-cache-memory", prefix_mem])
    if prefix_disk:
        parts.extend(["--prefix-cache-disk", prefix_disk])
    if prefix_disk_limit:
        parts.extend(["--prefix-cache-disk-limit", prefix_disk_limit])
    if prefix_drain:
        parts.append(f"--prefix-cache-drain-on-shutdown={prefix_drain}")
    if prefix_max_age:
        parts.extend(["--prefix-cache-max-age", prefix_max_age])
    if sleep_idle:
        parts.extend(["--sleep-on-idle", sleep_idle])
    if sleep_level:
        parts.extend(["--sleep-on-idle-level", sleep_level])
    if wake_req:
        parts.append(wake_req)
    if no_advertise:
        parts.append("--no-advertise")
    if dev_fp:
        parts.extend(["--dangerously-approve-key", dev_fp, "--dangerously-accept-publisher", dev_ns or "local-development"])
    if mem_limit:
        parts.extend(["--memory-limit", mem_limit])
    parts.extend(extra_args)
    rendered = []
    for p in parts:
        if p == "${PORT}":
            rendered.append("${PORT}")
        else:
            rendered.append(shlex.quote(p))
    return " ".join(rendered)

def describe_nano(manifest, drafts, record_key):
    mode = manifest.get("flare_mode")
    lossless = manifest.get("lossless_target")
    if mode:
        if lossless is True:
            prec = f"lossless target ({mode})"
        elif lossless is False:
            prec = f"non-lossless export ({mode})"
        else:
            prec = f"mode {mode}"
    else:
        rk = (record_key or "").lower()
        if rk.startswith("nano-opt2a"):
            prec = "non-lossless legacy record (OPT2a)"
        elif rk.startswith("nano-opt3"):
            prec = "non-lossless legacy record (OPT3)"
        elif rk.startswith("nano-opt1"):
            prec = "legacy OPT1 record (unverified manifest)"
        else:
            prec = "unknown precision (legacy record)"
    spec = f"MTP k={drafts}" if int(drafts) > 0 else "no speculation"
    return f"Mistral 5 Nano ({prec}, 30L Pixtral Vision, {spec})"

def describe_glimmer(manifest, drafts, record_key):
    kv = manifest.get("kv_dtype")
    if kv:
        kv_label = "BF16 KV (lossless)" if kv == "bf16" else f"{kv.upper()} KV"
    else:
        rk = (record_key or "").lower()
        if rk.startswith("glimmer-fp8"):
            kv_label = "FP8 KV (legacy record)"
        elif rk.startswith("glimmer-bf16"):
            kv_label = "BF16 KV (legacy record)"
        else:
            kv_label = "unknown KV precision (legacy record)"
    is_text = manifest.get("language_model_only")
    if is_text is None:
        is_text = text_only
    vision = "text-only" if is_text else "50L Vision"
    spec = f"DFlash-2 k={drafts}" if int(drafts) > 0 else "no speculation"
    lossless_target = manifest.get("lossless_target")
    if lossless_target is True:
        target_label = "QAT NVFP4 target"
    elif lossless_target is False:
        target_label = "QAT NVFP4 (non-lossless opts)"
    else:
        target_label = "QAT NVFP4 (legacy record)"
    return f"{target_label}, {kv_label}, {vision}, {spec}"

models = []
if os.environ.get("NANO_CORE"):
    nm = load_manifest(os.environ.get("NANO_MANIFEST", ""))
    models.append((
        os.environ["NANO_SERVED_NAME"],
        "Mistral 5 Nano 95B-A7B Uncensored (HyperFlare)",
        describe_nano(nm, os.environ["NANO_K"], os.environ.get("NANO_KEY", "")),
        build_cmd(
            os.environ["NANO_CORE"], os.environ["NANO_SERVED_NAME"], os.environ["NANO_K"],
            os.environ.get("NANO_EFF_CONC", ""), os.environ.get("NANO_DEV_FP", ""), os.environ.get("NANO_DEV_NS", "local-development"),
        ),
        resolve_concurrency_limit(os.environ.get("NANO_EFF_CONC", ""), os.environ.get("NANO_REC_CONC", ""), nm),
    ))
if os.environ.get("GLIMMER_CORE"):
    gm = load_manifest(os.environ.get("GLIMMER_MANIFEST", ""))
    models.append((
        os.environ["GLIMMER_SERVED_NAME"],
        "Muse Glimmer 1.5 30B NVFP4 Abliterated (HyperFlare)",
        describe_glimmer(gm, os.environ["GLIMMER_K"], os.environ.get("GLIMMER_KEY", "")),
        build_cmd(
            os.environ["GLIMMER_CORE"], os.environ["GLIMMER_SERVED_NAME"], os.environ["GLIMMER_K"],
            os.environ.get("GLIMMER_EFF_CONC", ""), os.environ.get("GLIMMER_DEV_FP", ""), os.environ.get("GLIMMER_DEV_NS", "local-development"),
        ),
        resolve_concurrency_limit(os.environ.get("GLIMMER_EFF_CONC", ""), os.environ.get("GLIMMER_REC_CONC", ""), gm),
    ))

lines = [
    "# Auto-generated by scripts/llama-swap-start.sh (local paths only; never commit).",
    "healthCheckTimeout: 180",
    f"unloadTimeout: {unload_timeout}",
    f"startPort: {start_port}",
    f"globalTTL: {global_ttl}",
    f"captureBuffer: {capture_buffer}",
    f"sendLoadingState: {'true' if send_loading else 'false'}",
    "logLevel: info",
]
if not perf_monitor:
    lines.extend([
        "performance:",
        "  disabled: true",
    ])
if has_api_key:
    lines.extend([
        "apiKeys:",
        '  - "${env.LLAMA_SWAP_API_KEY}"',
    ])
lines.append("")
models_start = len(lines)
lines.append("models:")
for mid, name, desc, cmd, conc_limit in models:
    lines.append(f"  {json.dumps(mid)}:")
    lines.append(f"    name: {json.dumps(name)}")
    lines.append(f"    description: {json.dumps(desc)}")
    lines.append(f"    cmd: {json.dumps(cmd)}")
    lines.append("    proxy: http://127.0.0.1:${PORT}")
    lines.append("    checkEndpoint: /health")
    lines.append(f"    concurrencyLimit: {conc_limit}")
    if has_api_key:
        lines.append("    disablePassthroughAuth: true")

if preload_id:
    lines.extend([
        "",
        "hooks:",
        "  on_startup:",
        "    preload:",
        f"      - {json.dumps(preload_id)}",
    ])

# Defense-in-depth: ensure no unexpected ${...} macro survived into models:/hooks: YAML (only ${PORT} is permitted).
models_yaml = "\n".join(lines[models_start:])
if "${" in models_yaml.replace("${PORT}", ""):
    sys.stderr.write("ERROR: Generated llama-swap models YAML contains unexpected '${' macro syntax; refusing to write config.\n")
    sys.exit(1)

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
PYEOF

# Validate generated config BEFORE stopping any running services.
if [[ -n "$API_KEY" ]]; then
  LLAMA_SWAP_API_KEY="$API_KEY" "$LLAMA_SWAP_BIN" -validate -config "$LLAMA_SWAP_TMP"
else
  "$LLAMA_SWAP_BIN" -validate -config "$LLAMA_SWAP_TMP"
fi

# Prepare disk prefix cache directory BEFORE stopping live services so unwritable paths fail closed.
if [[ -n "$FLARE_PASS_PREFIX_DISK" ]]; then
  if ! mkdir -p "$FLARE_PASS_PREFIX_DISK"; then
    echo "ERROR: Failed to create FLARE_PREFIX_CACHE_DISK directory '$FLARE_PASS_PREFIX_DISK'." >&2
    exit 1
  fi
fi

# Stop any running HyperFlare or previous llama-swap services now that config & cores are fully validated.
for svc in "$LLAMA_SWAP_SERVICE" "$FLARE_SERVICE" "nemochonk-hyperflare"; do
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

mv -f "$LLAMA_SWAP_TMP" "$LLAMA_SWAP_CONFIG"

if [[ -n "$API_KEY" ]]; then
  umask 077
  printf '%s' "$API_KEY" | python3 -c '
import sys
key = sys.stdin.read()
escaped = key.replace("\\", "\\\\").replace("\"", "\\\"")
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write(f"LLAMA_SWAP_API_KEY=\"{escaped}\"\n")
' "$LLAMA_SWAP_ENV_FILE"
  CLEANUP_ENV=1
else
  rm -f "$LLAMA_SWAP_ENV_FILE"
fi

if [[ "$HOST" == *:* && "$HOST" != \[*\] ]]; then
  LISTEN_ADDR="[${HOST}]:${PORT}"
else
  LISTEN_ADDR="${HOST}:${PORT}"
fi

SYSTEMD_PROPS=(
  --property=LimitMEMLOCK=infinity
  --property=KillMode=control-group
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
if [[ -n "$API_KEY" ]]; then
  SYSTEMD_PROPS+=(--property="EnvironmentFile=$LLAMA_SWAP_ENV_FILE")
fi

echo "Starting llama-swap (${LLAMA_SWAP_SERVICE}.service)..."
echo "  Config:  $LLAMA_SWAP_CONFIG"
echo "  Listen:  http://${LISTEN_ADDR}/v1  (Web UI: http://${LISTEN_ADDR}/ui/)"
echo "  Preload: ${PRELOAD_ID:-none (load on first request)}"
echo "  TTL:     ${LLAMA_SWAP_TTL}s (0 = keep active model warm until swapped), cpu_pin=${PIN_CPUS:-off}"

systemd-run --user --unit="$LLAMA_SWAP_SERVICE" --collect \
  "${SYSTEMD_PROPS[@]}" \
  "$LLAMA_SWAP_BIN" -config "$LLAMA_SWAP_CONFIG" -listen "$LISTEN_ADDR" >/dev/null

echo "Waiting for llama-swap on http://${PROBE_HOST}:${PORT}/v1/models..."
MAX_WAIT=60
ELAPSED=0
while (( ELAPSED < MAX_WAIT )); do
  UNIT_STATE="$(systemctl --user is-active "${LLAMA_SWAP_SERVICE}.service" 2>/dev/null || true)"
  if [[ "$UNIT_STATE" == "failed" ]] || { (( ELAPSED >= 4 )) && [[ "$UNIT_STATE" != "active" && "$UNIT_STATE" != "activating" ]]; }; then
    echo "ERROR: ${LLAMA_SWAP_SERVICE}.service exited during startup (state: ${UNIT_STATE:-unknown}). Last 60 log lines:" >&2
    journalctl --user -u "${LLAMA_SWAP_SERVICE}.service" -n 60 --no-pager >&2 || true
    exit 1
  fi
  if MODELS_JSON="$(_curl_with_auth -fsS --max-time 5 "http://${PROBE_HOST}:${PORT}/v1/models" 2>/dev/null)"; then
    CLEANUP_ENV=0
    echo "[OK] llama-swap is ready at http://${PROBE_HOST}:${PORT}/v1 in ${ELAPSED}s!"
    python3 -c '
import json, sys
data = json.load(sys.stdin)
ids = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
print("  Advertised models:", ids)
' <<< "$MODELS_JSON"
    echo "  Web UI: http://${PROBE_HOST}:${PORT}/ui/"
    echo "  Logs:   journalctl --user -u ${LLAMA_SWAP_SERVICE}.service -f"
    exit 0
  fi
  sleep 2
  ELAPSED=$((ELAPSED + 2))
done

echo "ERROR: Timed out after ${MAX_WAIT}s waiting for llama-swap. Check logs: journalctl --user -u ${LLAMA_SWAP_SERVICE}.service -f" >&2
exit 1
