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

FLARE_BIN="${FLARE_BIN:-$FLARE_ROOT/hyperflare/flare-cli/target/release/flare}"
if [[ ! -x "$FLARE_BIN" ]]; then
  echo "ERROR: flare binary not found at $FLARE_BIN. Run ./scripts/hyperflare-build.sh first." >&2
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

NANO_KEY="$(_flare_core_record_key_for nano)"
NANO_CORE="$(_read_record "$FLARE_ROOT/core-${NANO_KEY}.path")"
if [[ -n "$NANO_CORE" && ! -f "$NANO_CORE" ]]; then
  NANO_CORE=""
fi
case "$FLARE_MODE" in
  OPT1)  NANO_DEFAULT_K=5 ;;
  OPT2a) NANO_DEFAULT_K=3 ;;
  OPT3)  NANO_DEFAULT_K=7 ;;
  *)
    echo "ERROR: Unknown FLARE_MODE='$FLARE_MODE' (expected OPT1, OPT2a, or OPT3)." >&2
    exit 1
    ;;
esac
NANO_REC_K="$(_read_record "$FLARE_ROOT/core-${NANO_KEY}.mtp")"
if [[ "$NANO_REC_K" =~ ^[0-9]+$ ]]; then
  NANO_K="$NANO_REC_K"
else
  NANO_K="$NANO_DEFAULT_K"
fi
NANO_REC_CONC="$(_read_record "$FLARE_ROOT/core-${NANO_KEY}.concurrency")"

GLIMMER_KEY="$(_flare_core_record_key_for glimmer)"
GLIMMER_CORE="$(_read_record "$FLARE_ROOT/core-${GLIMMER_KEY}.path")"
if [[ -n "$GLIMMER_CORE" && ! -f "$GLIMMER_CORE" ]]; then
  GLIMMER_CORE=""
fi
GLIMMER_REC_K="$(_read_record "$FLARE_ROOT/core-${GLIMMER_KEY}.mtp")"
if [[ "$GLIMMER_REC_K" =~ ^[0-9]+$ ]]; then
  GLIMMER_K="$GLIMMER_REC_K"
else
  GLIMMER_K="$GLIMMER_FLARE_DRAFT_TOKENS"
fi
GLIMMER_REC_CONC="$(_read_record "$FLARE_ROOT/core-${GLIMMER_KEY}.concurrency")"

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

# Derive local-development publisher fingerprint for unattended flare runs
DEV_FP=""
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
fi

# Validate serve-time config before stopping any running services.
if [[ ! "$LLAMA_SWAP_START_PORT" =~ ^[0-9]+$ ]] || (( LLAMA_SWAP_START_PORT < 1024 || LLAMA_SWAP_START_PORT > 65000 )); then
  echo "ERROR: Invalid LLAMA_SWAP_START_PORT='$LLAMA_SWAP_START_PORT' (expected integer 1024..65000)." >&2
  exit 1
fi
if [[ ! "$LLAMA_SWAP_TTL" =~ ^[0-9]+$ ]]; then
  echo "ERROR: Invalid LLAMA_SWAP_TTL='$LLAMA_SWAP_TTL' (expected non-negative integer seconds)." >&2
  exit 1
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

# Probe supported flare run flags once before generating llama-swap.yaml.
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

# Stop any running HyperFlare or previous llama-swap services first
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

mkdir -p "$FLARE_ROOT"
LLAMA_SWAP_CONFIG="$FLARE_ROOT/llama-swap.yaml"
LLAMA_SWAP_ENV_FILE="$FLARE_ROOT/.llama-swap.env"
CLEANUP_ENV=0
trap 'if [[ "$CLEANUP_ENV" == "1" ]]; then rm -f "$LLAMA_SWAP_ENV_FILE"; fi' EXIT

if [[ -n "$API_KEY" ]]; then
  umask 077
  python3 -c '
import sys
key = sys.argv[1]
if "\n" in key or "\r" in key:
    raise SystemExit("ERROR: API_KEY must not contain newline characters.")
escaped = key.replace("\\", "\\\\").replace("\"", "\\\"")
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(f"LLAMA_SWAP_API_KEY=\"{escaped}\"\n")
' "$API_KEY" "$LLAMA_SWAP_ENV_FILE"
  CLEANUP_ENV=1
else
  rm -f "$LLAMA_SWAP_ENV_FILE"
fi

# Generate llama-swap.yaml cleanly (never embeds API_KEY directly; uses ${env.LLAMA_SWAP_API_KEY})
FLARE_BIN="$FLARE_BIN" \
FLARE_SCHEDULER_POLICY="$FLARE_SCHEDULER_POLICY" \
FLARE_MEMORY_LIMIT="$FLARE_MEMORY_LIMIT" \
FLARE_SERVE_MAX_CONCURRENCY="$FLARE_SERVE_MAX_CONCURRENCY" \
FLARE_MTP_ADAPTIVE_VERIFICATION="$FLARE_MTP_ADAPTIVE_VERIFICATION" \
FLARE_PASS_KV_CODEC="$FLARE_PASS_KV_CODEC" \
FLARE_PASS_KV_EXTEND="$FLARE_PASS_KV_EXTEND" \
FLARE_LANGUAGE_MODEL_ONLY="$FLARE_LANGUAGE_MODEL_ONLY" \
DEV_FP="$DEV_FP" \
EXTRA_FLARE_ARGS="${EXTRA_FLARE_ARGS:-}" \
LLAMA_SWAP_START_PORT="$LLAMA_SWAP_START_PORT" \
LLAMA_SWAP_TTL="$LLAMA_SWAP_TTL" \
HAS_API_KEY="$([[ -n "$API_KEY" ]] && echo 1 || echo 0)" \
PRELOAD_ID="$PRELOAD_ID" \
NANO_CORE="$NANO_CORE" \
NANO_SERVED_NAME="$NANO_SERVED_NAME" \
NANO_K="$NANO_K" \
NANO_REC_CONC="$NANO_REC_CONC" \
GLIMMER_CORE="$GLIMMER_CORE" \
GLIMMER_SERVED_NAME="$GLIMMER_SERVED_NAME" \
GLIMMER_K="$GLIMMER_K" \
GLIMMER_REC_CONC="$GLIMMER_REC_CONC" \
python3 - "$LLAMA_SWAP_CONFIG" <<'PYEOF'
import json, os, shlex, sys

out_path = sys.argv[1]
flare_bin = os.environ["FLARE_BIN"]
policy = os.environ["FLARE_SCHEDULER_POLICY"]
mem_limit = os.environ.get("FLARE_MEMORY_LIMIT", "")
serve_concurrency = os.environ.get("FLARE_SERVE_MAX_CONCURRENCY", "")
adaptive_mode = os.environ.get("FLARE_MTP_ADAPTIVE_VERIFICATION", "auto")
kv_codec = os.environ.get("FLARE_PASS_KV_CODEC", "")
kv_extend = os.environ.get("FLARE_PASS_KV_EXTEND", "")
text_only = os.environ.get("FLARE_LANGUAGE_MODEL_ONLY", "0") == "1"
dev_fp = os.environ.get("DEV_FP", "")
extra_args = shlex.split(os.environ.get("EXTRA_FLARE_ARGS", "")) if os.environ.get("EXTRA_FLARE_ARGS") else []
start_port = int(os.environ["LLAMA_SWAP_START_PORT"])
global_ttl = int(os.environ["LLAMA_SWAP_TTL"])
has_api_key = os.environ.get("HAS_API_KEY") == "1"
preload_id = os.environ.get("PRELOAD_ID", "")

def build_cmd(core_path, served_name, drafts, recorded_conc):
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
    eff_conc = serve_concurrency
    if not eff_conc and recorded_conc.isdigit() and int(recorded_conc) > 8:
        eff_conc = recorded_conc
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
    if dev_fp:
        parts.extend(["--dangerously-approve-key", dev_fp, "--dangerously-accept-publisher", "local-development"])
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

models = []
if os.environ.get("NANO_CORE"):
    nano_vision = "text-only" if text_only else "30L Pixtral Vision"
    models.append((
        os.environ["NANO_SERVED_NAME"],
        "Mistral 5 Nano 95B-A7B Uncensored (HyperFlare)",
        f"100% lossless native MXFP4/MXFP8/BF16, {nano_vision}, 1M context",
        build_cmd(os.environ["NANO_CORE"], os.environ["NANO_SERVED_NAME"], os.environ["NANO_K"], os.environ.get("NANO_REC_CONC", "")),
    ))
if os.environ.get("GLIMMER_CORE"):
    glimmer_vision = "text-only" if text_only else "50L Vision"
    models.append((
        os.environ["GLIMMER_SERVED_NAME"],
        "Muse Glimmer 1.5 30B NVFP4 Abliterated (HyperFlare)",
        f"QAT ModelOpt NVFP4, {glimmer_vision}, 5-layer DFlash-2 speculative decoding",
        build_cmd(os.environ["GLIMMER_CORE"], os.environ["GLIMMER_SERVED_NAME"], os.environ["GLIMMER_K"], os.environ.get("GLIMMER_REC_CONC", "")),
    ))

lines = [
    "# Auto-generated by scripts/llama-swap-start.sh (local paths only; never commit).",
    "healthCheckTimeout: 180",
    "unloadTimeout: 30",
    f"startPort: {start_port}",
    f"globalTTL: {global_ttl}",
    "sendLoadingState: true",
    "logLevel: info",
]
if has_api_key:
    lines.extend([
        "apiKeys:",
        '  - "${env.LLAMA_SWAP_API_KEY}"',
    ])
lines.append("")
lines.append("models:")
for mid, name, desc, cmd in models:
    lines.append(f"  {json.dumps(mid)}:")
    lines.append(f"    name: {json.dumps(name)}")
    lines.append(f"    description: {json.dumps(desc)}")
    lines.append(f"    cmd: {json.dumps(cmd)}")
    lines.append("    proxy: http://127.0.0.1:${PORT}")
    lines.append("    checkEndpoint: /v1/models")

if preload_id:
    lines.extend([
        "",
        "hooks:",
        "  on_startup:",
        "    preload:",
        f"      - {json.dumps(preload_id)}",
    ])

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
PYEOF

# Validate generated config before starting systemd service
if [[ -n "$API_KEY" ]]; then
  LLAMA_SWAP_API_KEY="$API_KEY" "$LLAMA_SWAP_BIN" -validate -config "$LLAMA_SWAP_CONFIG"
else
  "$LLAMA_SWAP_BIN" -validate -config "$LLAMA_SWAP_CONFIG"
fi

if [[ "$HOST" == *:* && "$HOST" != \[*\] ]]; then
  LISTEN_ADDR="[${HOST}]:${PORT}"
else
  LISTEN_ADDR="${HOST}:${PORT}"
fi

SYSTEMD_PROPS=(
  --property=LimitMEMLOCK=infinity
  --property=KillMode=control-group
  --setenv="HOME=$HOME"
)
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

CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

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
  if MODELS_JSON="$(curl -fsS --max-time 5 ${CURL_AUTH[@]+"${CURL_AUTH[@]}"} "http://${PROBE_HOST}:${PORT}/v1/models" 2>/dev/null)"; then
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
