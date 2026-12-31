#!/usr/bin/env bash
# Shared configuration loader (sourced by scripts/*).
# Select which model to operate on with MODEL=nano (default) or MODEL=glimmer.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Ensure common user/CUDA toolchains are on PATH in non-login and agent subshells.
for _p in "${CUDA_HOME:-/usr/local/cuda}/bin" "$HOME/.cargo/bin" "$HOME/.local/bin"; do
  if [[ -d "$_p" && ":$PATH:" != *":$_p:"* ]]; then
    export PATH="$_p:$PATH"
  fi
done
unset _p

# Load .env with standard precedence: CLI env vars > .env > script defaults.
if [[ -f "$REPO_ROOT/.env" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    _line="${_line%$'\r'}"
    [[ "$_line" =~ ^[[:space:]]*(#|$) ]] && continue
    _line="${_line#export }"
    if [[ "$_line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      _k="${BASH_REMATCH[1]}"
      _v="${BASH_REMATCH[2]}"
      if [[ -z "${!_k+x}" ]]; then
        if [[ "$_v" =~ ^\"(.*)\"[[:space:]]*(#.*)?$ ]]; then
          _v="${BASH_REMATCH[1]}"
          _v="${_v//\$HOME/$HOME}"
          _v="${_v//\$\{HOME\}/$HOME}"
        elif [[ "$_v" =~ ^\'(.*)\'[[:space:]]*(#.*)?$ ]]; then
          _v="${BASH_REMATCH[1]}"
        else
          # Strip unquoted inline comments (preceded by whitespace) and trailing whitespace
          _v="${_v%%[[:space:]]#*}"
          _v="${_v#"${_v%%[![:space:]]*}"}"
          _v="${_v%"${_v##*[![:space:]]}"}"
          _v="${_v//\$HOME/$HOME}"
          _v="${_v//\$\{HOME\}/$HOME}"
        fi
        export "$_k=$_v"
      fi
    fi
  done < "$REPO_ROOT/.env"
  unset _line _k _v
fi

_abs_path() {
  local p="${1/#\~/$HOME}"
  if [[ "$p" != /* ]]; then
    p="$PWD/$p"
  fi
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p" 2>/dev/null || printf '%s' "$p"
  else
    printf '%s' "$p"
  fi
}

# Active model selector: nano (Mistral 5 NemoChonk 95B) | glimmer (Muse Glimmer 1.5 30B NVFP4)
# download.sh also accepts MODEL=all to fetch both checkpoints.
MODEL="${MODEL:-nano}"

# Model 1: Mistral 5 Nano Uncensored (~63.3 GB, native lossless MXFP4/MXFP8/BF16)
NANO_HF_REPO="${NANO_HF_REPO:-${HF_REPO:-OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored}}"
NANO_HF_REVISION="${NANO_HF_REVISION:-}"
NANO_MODEL_DIR="$(_abs_path "${NANO_MODEL_DIR:-${MODEL_DIR:-$HOME/models/nemochonk-openuncensored}}")"
NANO_SERVED_NAME="${NANO_SERVED_NAME:-nemochonk-nano}"

# Model 2: Meta Muse Glimmer 1.5 30B QAT NVFP4 Abliterated (~17.4 GB + ~1.9 GB DFlash-2 assistant)
GLIMMER_HF_REPO="${GLIMMER_HF_REPO:-satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated}"
GLIMMER_HF_REVISION="${GLIMMER_HF_REVISION:-}"
GLIMMER_ASSISTANT_REPO="${GLIMMER_ASSISTANT_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
GLIMMER_ASSISTANT_REVISION="${GLIMMER_ASSISTANT_REVISION:-}"
GLIMMER_MODEL_DIR="$(_abs_path "${GLIMMER_MODEL_DIR:-$HOME/models/muse-glimmer-1.5-nvfp4-abliterated}")"
if [[ -n "${GLIMMER_ASSISTANT_DIR:-}" ]]; then
  GLIMMER_ASSISTANT_DIR="$(_abs_path "$GLIMMER_ASSISTANT_DIR")"
elif [[ "$GLIMMER_ASSISTANT_REPO" == "meta-models/Muse-Glimmer-1.5-30B-assistant" ]]; then
  # Keep the optional BF16 assistant (#807) separate from the NVFP4 assistant so stale index/quant files never mix.
  GLIMMER_ASSISTANT_DIR="${GLIMMER_MODEL_DIR}/assistant-bf16"
else
  GLIMMER_ASSISTANT_DIR="${GLIMMER_MODEL_DIR}/assistant"
fi
GLIMMER_SERVED_NAME="${GLIMMER_SERVED_NAME:-muse-glimmer-1.5}"

# Resolve active model variables (for single-model scripts)
case "$MODEL" in
  nano)
    ACTIVE_HF_REPO="$NANO_HF_REPO"
    ACTIVE_MODEL_DIR="$NANO_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME:-$NANO_SERVED_NAME}"
    ;;
  glimmer)
    ACTIVE_HF_REPO="$GLIMMER_HF_REPO"
    ACTIVE_MODEL_DIR="$GLIMMER_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME:-$GLIMMER_SERVED_NAME}"
    ;;
  all)
    # Valid only for scripts/download.sh; individual serve scripts reject MODEL=all.
    ACTIVE_HF_REPO="$NANO_HF_REPO"
    ACTIVE_MODEL_DIR="$NANO_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME:-$NANO_SERVED_NAME}"
    ;;
  *)
    echo "ERROR: Unknown MODEL='$MODEL' (expected 'nano', 'glimmer', or 'all' for download.sh)." >&2
    exit 1
    ;;
esac

# Backward-compatible aliases
HF_REPO="$ACTIVE_HF_REPO"
MODEL_DIR="$ACTIVE_MODEL_DIR"
SERVED_MODEL_NAME="$ACTIVE_SERVED_NAME"

# Shared API settings
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-}"

# Host to probe locally in start/verify scripts
if [[ -z "$HOST" || "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  PROBE_HOST="127.0.0.1"
elif [[ "$HOST" == *:* && "$HOST" != \[*\] ]]; then
  PROBE_HOST="[$HOST]"
else
  PROBE_HOST="$HOST"
fi

# Official vLLM Nightly settings
IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
PULL_IMAGE="${PULL_IMAGE:-1}"
CONTAINER_NAME="${CONTAINER_NAME:-spark-vllm}"
DOCKER_GPU_MODE="${DOCKER_GPU_MODE:-auto}"
DOCKER_RESTART_POLICY="${DOCKER_RESTART_POLICY:-unless-stopped}"
# Nano vLLM defaults (verified DGX Spark)
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.65}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MTP_TOKENS="${MTP_TOKENS:-3}"
# Glimmer vLLM defaults (official vLLM Muse-Glimmer-1.5-30B.yaml DGX Spark)
GLIMMER_GPU_MEMORY_UTILIZATION="${GLIMMER_GPU_MEMORY_UTILIZATION:-0.70}"
GLIMMER_MAX_MODEL_LEN="${GLIMMER_MAX_MODEL_LEN:-auto}"
GLIMMER_DFLASH_TOKENS="${GLIMMER_DFLASH_TOKENS:-15}"
GLIMMER_MAX_NUM_SEQS="${GLIMMER_MAX_NUM_SEQS:-64}"
TEXT_ONLY="${TEXT_ONLY:-0}"

# Official NVIDIA HyperFlare settings (shared build for both models)
FLARE_ROOT="$(_abs_path "${FLARE_ROOT:-$HOME/dgx-spark-flare}")"
FLARE_SERVICE="${FLARE_SERVICE:-spark-hyperflare}"
HYPERFLARE_REF="${HYPERFLARE_REF:-main}"
RECIPES_REF="${RECIPES_REF:-main}"
# Optional space/comma-separated upstream PR numbers to merge locally (default: empty = pure main).
# Already-merged PRs are skipped as a no-op so older lists such as "543 631 630" keep working.
# Example: HYPERFLARE_PR_NUMBERS="1302" adds --no-gpu-kv-codec (reclaims 8 KV-codec SMs on R580/CUDA 13.0 or 2 SMs on R595+/CUDA 13.1+).
HYPERFLARE_PR_NUMBERS="${HYPERFLARE_PR_NUMBERS:-}"
RECIPES_PR_NUMBERS="${RECIPES_PR_NUMBERS:-}"
FLARE_MODE="${FLARE_MODE:-OPT1}"
FLARE_MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-110G}"
FLARE_SCHEDULER_POLICY="${FLARE_SCHEDULER_POLICY:-balanced}"
case "$FLARE_SCHEDULER_POLICY" in
  balanced|throughput|interactive) ;;
  *)
    echo "ERROR: Unknown FLARE_SCHEDULER_POLICY='$FLARE_SCHEDULER_POLICY' (expected balanced, throughput, or interactive)." >&2
    exit 1
    ;;
esac
FLARE_AUTOTUNE_EFFORT="${FLARE_AUTOTUNE_EFFORT:-audit}"
FLARE_LOCK_GPU_CLOCKS="${FLARE_LOCK_GPU_CLOCKS:-0}"
FLARE_MAX_CONCURRENCY="${FLARE_MAX_CONCURRENCY:-4}"
FLARE_IMAGE_CONCURRENCY="${FLARE_IMAGE_CONCURRENCY:-2}"
# Speculative token capacity (default 64; raise to 128 when exporting FLARE_MAX_CONCURRENCY=16..32).
FLARE_SPEC_TOKEN_CAPACITY="${FLARE_SPEC_TOKEN_CAPACITY:-64}"
# Glimmer packed-verification graph budget (empty = upstream default 16; e.g. 32 at C=16..32).
FLARE_SPEC_GRAPH_BUDGET="${FLARE_SPEC_GRAPH_BUDGET:-}"
# Reclaim 8 SMs reserved for GPU KV codec on GB10 R580 (NVIDIA/hyperflare-inference#1302):
#   auto (enable when installed ignition supports --no-gpu-kv-codec) | 1/on | 0/off.
FLARE_NO_GPU_KV_CODEC="${FLARE_NO_GPU_KV_CODEC:-auto}"
# Serve-time KV codec / UMA extend settings (passed when supported by flare run):
#   off keeps GPU KV codec off so it never competes for SMs on 48-SM GB10.
FLARE_LOSSLESS_KV_COMPRESSION="${FLARE_LOSSLESS_KV_COMPRESSION:-off}"
FLARE_KV_CACHE_EXTEND="${FLARE_KV_CACHE_EXTEND:-}"
# Lossless Nano export speedups (auto = enable when supported by installed hyperflare-recipes)
FLARE_LM_HEAD_QUANT="${FLARE_LM_HEAD_QUANT:-auto}"
FLARE_EXPERT_SCALE_COMPRESSION="${FLARE_EXPERT_SCALE_COMPRESSION:-auto}"
# Nano lossless multi-thread prefill packing (0 = off, 1 = enable; requires re-export):
#   NANO_PACKED_PREFILL=1 (--packed-prefill, #609): batch concurrent short prompts in 1 pass.
#   NANO_MIXED_PREFILL=1  (--mixed-prefill,  #610): pack 1 prompt chunk alongside active decode/verify lanes.
NANO_PACKED_PREFILL="${NANO_PACKED_PREFILL:-0}"
NANO_MIXED_PREFILL="${NANO_MIXED_PREFILL:-0}"
# Nano LocalSpark lossless draft-only local window (empty = off; integer >= 16, e.g. 256):
#   Replaces paged MTP KV & draft DSA indexer scans (-17.96% KV page size; incompatible with packed/mixed prefill).
NANO_MTP_LOCAL_WINDOW="${NANO_MTP_LOCAL_WINDOW:-}"
# Glimmer HyperFlare defaults (#588; parallel DFlash-2 supports up to 15 drafts)
GLIMMER_KV_DTYPE="${GLIMMER_KV_DTYPE:-fp8}"
GLIMMER_FLARE_DRAFT_TOKENS="${GLIMMER_FLARE_DRAFT_TOKENS:-11}"

# Opt-in HyperFlare export/serve knobs. Empty / 0 keeps current lossless defaults.
# Prefill chunk: empty = 4096 (nano) / 2048 (glimmer). Requires re-export.
FLARE_PREFILL_CHUNK_SIZE="${FLARE_PREFILL_CHUNK_SIZE:-}"
# 1 = export with --language-model-only (omit vision weights/graphs). Requires re-export.
FLARE_LANGUAGE_MODEL_ONLY="${FLARE_LANGUAGE_MODEL_ONLY:-0}"
# Nano only: empty = default CSF/native MoE. e4m1 = 6-bit bit-exact lossless compact-sparse W2_T (#746/#786).
# (auto / e3m1 are LOSSY 5-bit on Nano and rejected by hyperflare-export.sh.)
NANO_MOE_W2_COMPACT="${NANO_MOE_W2_COMPACT:-}"
# Nano only: empty = checkpoint dense precision. mxfp8 is LOSSY (#812).
NANO_DENSE_QUANT="${NANO_DENSE_QUANT:-}"
# Glimmer only: empty = checkpoint draft precision.
# GLIMMER_DRAFT_BODY_QUANT=nvfp4 (#807) changes only the DFlash-2 draft model (works on NVFP4 or BF16 assistant).
# GLIMMER_DRAFT_HEAD_QUANT=nvfp4 (#805) is only for FP8/BF16-lm_head checkpoints (redundant on satellitedown/Meta NVFP4).
GLIMMER_DRAFT_HEAD_QUANT="${GLIMMER_DRAFT_HEAD_QUANT:-}"
GLIMMER_DRAFT_BODY_QUANT="${GLIMMER_DRAFT_BODY_QUANT:-}"
# Serve-time concurrency override (no re-export). Empty = auto (note: when an exported core has
# concurrency > 8, hyperflare-start.sh passes that value explicitly to bypass flare run's GB10 C=8 auto-cap).
FLARE_SERVE_MAX_CONCURRENCY="${FLARE_SERVE_MAX_CONCURRENCY:-}"
# Adaptive verification at serve time: auto (default: honor exported core, which is adaptive-on) | 1/on | 0/off (--no-mtp-adaptive-verification).
FLARE_MTP_ADAPTIVE_VERIFICATION="${FLARE_MTP_ADAPTIVE_VERIFICATION:-auto}"

# Host CPU pinning for systemd --user services (HyperFlare & llama-swap):
#   auto   = detect ARM Cortex-X925 P-cores (implementer 0x41, part 0xd85) on GB10 to avoid A725 E-core migrations
#   off    = disable CPUAffinity pinning
#   <list> = explicit systemd CPUAffinity spec (e.g. "5-9,15-19" for all 10 GB10 X925 P-cores, or "5-9")
SPARK_CPU_AFFINITY="${SPARK_CPU_AFFINITY:-auto}"

# Opt-in vLLM Nightly knobs. Empty keeps current start.sh defaults.
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-}"
# vLLM --linear-backend override (replaces removed VLLM_NVFP4_GEMM_BACKEND env var in vllm:nightly).
VLLM_LINEAR_BACKEND="${VLLM_LINEAR_BACKEND:-${VLLM_NVFP4_GEMM_BACKEND:-}}"

# Detect ARM Cortex-X925 P-core CPU list on NVIDIA GB10 (implementer 0x41, part 0xd85 vs A725 0xd87) for lossless CPU pinning.
_detect_spark_pcores() {
  if [[ ! -r /proc/cpuinfo ]]; then
    return 0
  fi
  python3 - <<'PY' 2>/dev/null || true
cpu = None
impl = None
part = None
pcores = []
ecores = []

def flush():
    if cpu is not None and impl == "0x41":
        if part == "0xd85":
            pcores.append(cpu)
        elif part == "0xd87":
            ecores.append(cpu)

with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
    for raw in f:
        line = raw.strip()
        if not line:
            flush()
            cpu = impl = part = None
            continue
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        if k == "processor":
            flush()
            impl = part = None
            try:
                cpu = int(v)
            except ValueError:
                cpu = None
        elif k == "CPU implementer":
            impl = v.lower()
        elif k == "CPU part":
            part = v.lower()
flush()

if pcores and ecores:
    pcores = sorted(set(pcores))
    ranges = []
    start = prev = pcores[0]
    for c in pcores[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    print(",".join(ranges))
PY
}

_resolve_cpu_affinity() {
  case "$SPARK_CPU_AFFINITY" in
    ""|off|none)
      return 0
      ;;
    auto)
      _detect_spark_pcores
      ;;
    *)
      if [[ ! "$SPARK_CPU_AFFINITY" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
        echo "ERROR: Invalid SPARK_CPU_AFFINITY='$SPARK_CPU_AFFINITY' (expected auto, off, or CPU list like '5-9,15-19' or '5-9')." >&2
        return 1
      fi
      printf '%s' "$SPARK_CPU_AFFINITY"
      ;;
  esac
}

# Enforce mutual exclusion across GPU inference engines on shared 128 GB unified memory.
# Usage: _assert_no_other_engines <self_tag>   (self_tag: vllm | hyperflare | llama-swap)
_assert_no_other_engines() {
  local self="$1"
  if [[ "${FORCE:-0}" == "1" ]]; then
    return 0
  fi
  if [[ "$self" != "vllm" ]] && command -v docker >/dev/null 2>&1; then
    local cname
    for cname in "$CONTAINER_NAME" "nemochonk-nano-vllm" "spark-vllm-glimmer"; do
      if docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null | grep -qx "true"; then
        echo "ERROR: vLLM container '$cname' is currently running. Stop it first with ./scripts/stop.sh (or set FORCE=1)." >&2
        return 1
      fi
    done
  fi
  if command -v systemctl >/dev/null 2>&1; then
    if [[ "$self" != "llama-swap" ]] && systemctl --user is-active --quiet "${LLAMA_SWAP_SERVICE}.service" 2>/dev/null; then
      echo "ERROR: llama-swap service '${LLAMA_SWAP_SERVICE}.service' is currently running. Stop it first with ./scripts/llama-swap-stop.sh (or set FORCE=1)." >&2
      return 1
    fi
    if [[ "$self" != "hyperflare" && "$self" != "llama-swap" ]]; then
      local svc
      for svc in "$FLARE_SERVICE" "nemochonk-hyperflare"; do
        if systemctl --user is-active --quiet "${svc}.service" 2>/dev/null; then
          echo "ERROR: HyperFlare service '${svc}.service' is currently running. Stop it first with ./scripts/hyperflare-stop.sh (or set FORCE=1)." >&2
          return 1
        fi
      done
    fi
  fi
}

_flare_core_record_key_for() {
  local model="$1"
  local key=""
  if [[ "$model" == "nano" ]]; then
    key="nano-${FLARE_MODE}"
    if [[ -n "$NANO_MOE_W2_COMPACT" ]]; then
      key="${key}-w2-${NANO_MOE_W2_COMPACT}"
    fi
    if [[ -n "$NANO_DENSE_QUANT" ]]; then
      key="${key}-dense-${NANO_DENSE_QUANT}"
    fi
    if [[ "$NANO_PACKED_PREFILL" == "1" ]]; then
      key="${key}-packedpf"
    fi
    if [[ "$NANO_MIXED_PREFILL" == "1" ]]; then
      key="${key}-mixedpf"
    fi
    if [[ -n "$NANO_MTP_LOCAL_WINDOW" ]]; then
      key="${key}-mtpw-${NANO_MTP_LOCAL_WINDOW}"
    fi
  elif [[ "$model" == "glimmer" ]]; then
    key="glimmer-${GLIMMER_KV_DTYPE}"
    if [[ "$GLIMMER_ASSISTANT_REPO" == "meta-models/Muse-Glimmer-1.5-30B-assistant" ]]; then
      key="${key}-asst-bf16"
    elif [[ "$GLIMMER_ASSISTANT_DIR" != "${GLIMMER_MODEL_DIR}/assistant" ]]; then
      key="${key}-asst-custom"
    fi
    if [[ -n "$GLIMMER_DRAFT_HEAD_QUANT" ]]; then
      key="${key}-dhead-${GLIMMER_DRAFT_HEAD_QUANT}"
    fi
    if [[ -n "$GLIMMER_DRAFT_BODY_QUANT" ]]; then
      key="${key}-dbody-${GLIMMER_DRAFT_BODY_QUANT}"
    fi
    if [[ -n "$FLARE_SPEC_GRAPH_BUDGET" ]]; then
      key="${key}-gbudget-${FLARE_SPEC_GRAPH_BUDGET}"
    fi
  else
    echo "ERROR: _flare_core_record_key_for expected nano or glimmer, got '$model'." >&2
    return 1
  fi
  if [[ "$FLARE_LANGUAGE_MODEL_ONLY" == "1" ]]; then
    key="${key}-text"
  fi
  if [[ -n "$FLARE_PREFILL_CHUNK_SIZE" ]]; then
    key="${key}-chunk-${FLARE_PREFILL_CHUNK_SIZE}"
  fi
  if [[ "$FLARE_MAX_CONCURRENCY" != "4" ]]; then
    key="${key}-c${FLARE_MAX_CONCURRENCY}"
  fi
  if [[ "$FLARE_SPEC_TOKEN_CAPACITY" != "64" ]]; then
    key="${key}-cap${FLARE_SPEC_TOKEN_CAPACITY}"
  fi
  if [[ "$FLARE_NO_GPU_KV_CODEC" == "1" || "$FLARE_NO_GPU_KV_CODEC" == "on" ]]; then
    key="${key}-nogpukv"
  elif [[ "$FLARE_NO_GPU_KV_CODEC" == "0" || "$FLARE_NO_GPU_KV_CODEC" == "off" ]]; then
    key="${key}-gpukv"
  fi
  printf '%s' "$key"
}

# Optional llama-swap on-demand model auto-swapper (wraps exported HyperFlare cores on :8000/v1)
LLAMA_SWAP_SERVICE="${LLAMA_SWAP_SERVICE:-spark-llama-swap}"
LLAMA_SWAP_VERSION="${LLAMA_SWAP_VERSION:-}"
LLAMA_SWAP_START_PORT="${LLAMA_SWAP_START_PORT:-10001}"
LLAMA_SWAP_TTL="${LLAMA_SWAP_TTL:-0}"
LLAMA_SWAP_PRELOAD="${LLAMA_SWAP_PRELOAD:-nano}"
