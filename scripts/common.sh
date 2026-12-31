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
        if [[ "$_v" =~ ^\"(([^\"\\]|\\.)*)\"[[:space:]]*(#.*)?$ ]]; then
          _v="${BASH_REMATCH[1]}"
          _v="${_v//\\\"/\"}"
          _v="${_v//\\\\/\\}"
          _v="${_v//\$HOME/$HOME}"
          _v="${_v//\$\{HOME\}/$HOME}"
        elif [[ "$_v" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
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

# Canonical non-negative decimal integer check (rejects leading-zero octal traps such as 08/09).
_is_uint() {
  [[ "${1:-}" =~ ^(0|[1-9][0-9]*)$ ]]
}

_short_hash() {
  local len="${2:-10}"
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$1" | sha256sum | cut -c1-"$len"
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:int(sys.argv[2])])' "$1" "$len"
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
elif [[ "$GLIMMER_ASSISTANT_REPO" == "meta-models/Muse-Glimmer-1.5-30B-assistant" && -z "$GLIMMER_ASSISTANT_REVISION" ]]; then
  # Keep the optional BF16 assistant (#807) separate from the NVFP4 assistant so stale index/quant files never mix.
  GLIMMER_ASSISTANT_DIR="${GLIMMER_MODEL_DIR}/assistant-bf16"
elif [[ "$GLIMMER_ASSISTANT_REPO" == "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant" && -z "$GLIMMER_ASSISTANT_REVISION" ]]; then
  GLIMMER_ASSISTANT_DIR="${GLIMMER_MODEL_DIR}/assistant"
else
  # Keep third-party or revision-pinned DFlash-2 assistants isolated from the default assistant/ directory.
  GLIMMER_ASSISTANT_DIR="${GLIMMER_MODEL_DIR}/assistant-$(_short_hash "${GLIMMER_ASSISTANT_REPO}|${GLIMMER_ASSISTANT_REVISION}" 8)"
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
# Rust build flags for flare-cli (--profile dist adds thin LTO + codegen-units=1; set FLARE_RUSTFLAGS="" to disable -C target-cpu=native).
FLARE_RUSTFLAGS="${FLARE_RUSTFLAGS--C target-cpu=native}"
# Memory limit at serve time: empty = HyperFlare auto/greedy (retains automatic ~8 GiB host/OS reserve and maximizes KV cache on clean 119.7 GiB GB10).
# Avoid fixed numeric limits like 110G unless explicitly needed (numeric limits zero out helios unified_reserve/device_headroom); use relative reserves like -10G for extra host cushion.
FLARE_MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-}"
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
# Speculative token capacity (default 64; raise to 128 when exporting FLARE_MAX_CONCURRENCY=16..32; set 12 for dedicated C=1 Glimmer k=11).
FLARE_SPEC_TOKEN_CAPACITY="${FLARE_SPEC_TOKEN_CAPACITY:-64}"
# Glimmer packed-verification graph budget (empty = upstream default 16; e.g. 32 at C=16..32, 16 at C=1).
FLARE_SPEC_GRAPH_BUDGET="${FLARE_SPEC_GRAPH_BUDGET:-}"
# Also capture MTP-disabled (W=1) execution graphs so serve-time draft tokens = 0 works for genuine target-only A/B baselines (0|1).
FLARE_INCLUDE_NO_MTP="${FLARE_INCLUDE_NO_MTP:-0}"
# Reclaim KV-codec SMs on 48-SM GB10 (NVIDIA/hyperflare-inference#1302):
#   auto (enable when installed ignition supports --no-gpu-kv-codec) | 1/on | 0/off.
FLARE_NO_GPU_KV_CODEC="${FLARE_NO_GPU_KV_CODEC:-auto}"
# Serve-time KV codec / UMA extend / prefix-cache host memory (passed when supported by flare run):
#   off keeps GPU KV codec off so it never competes for SMs on 48-SM GB10.
FLARE_LOSSLESS_KV_COMPRESSION="${FLARE_LOSSLESS_KV_COMPRESSION:-off}"
FLARE_KV_CACHE_EXTEND="${FLARE_KV_CACHE_EXTEND:-}"
# Warm host memory for prefix checkpoints (e.g. 8G, 1.5G, 8GiB, or 0; empty = flare default).
FLARE_PREFIX_CACHE_MEMORY="${FLARE_PREFIX_CACHE_MEMORY:-}"
# Lossless Nano export speedups (auto = enable when supported by installed hyperflare-recipes)
FLARE_LM_HEAD_QUANT="${FLARE_LM_HEAD_QUANT:-auto}"
FLARE_EXPERT_SCALE_COMPRESSION="${FLARE_EXPERT_SCALE_COMPRESSION:-auto}"
# Nano speculative draft depth (decoupled from Glimmer; NANO_FLARE_DRAFT_TOKENS falls back to legacy MTP_DRAFT_TOKENS, then mode default 5/3/7).
NANO_FLARE_DRAFT_TOKENS="${NANO_FLARE_DRAFT_TOKENS:-}"
# Track whether user explicitly passed DRAFT_HEAD_QUANT (default nvfp4 is auto-omitted when Nano drafts=0).
_DRAFT_HEAD_QUANT_EXPLICIT=0
if [[ -n "${DRAFT_HEAD_QUANT+x}" ]]; then
  _DRAFT_HEAD_QUANT_EXPLICIT=1
fi
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-nvfp4}"
# Nano lossless multi-thread prefill packing (0 = off, 1 = enable; requires re-export):
#   NANO_PACKED_PREFILL=1 (--packed-prefill, #609): batch concurrent short prompts in 1 pass.
#   NANO_MIXED_PREFILL=1  (--mixed-prefill,  #610): pack 1 prompt chunk alongside active decode/verify lanes.
NANO_PACKED_PREFILL="${NANO_PACKED_PREFILL:-0}"
NANO_MIXED_PREFILL="${NANO_MIXED_PREFILL:-0}"
# Nano LocalSpark lossless draft-only local window (empty = off; integer >= 16, e.g. 256):
#   Replaces paged MTP KV & draft DSA indexer scans (-17.96% KV page size; incompatible with packed/mixed prefill).
NANO_MTP_LOCAL_WINDOW="${NANO_MTP_LOCAL_WINDOW:-}"
# Nano opt-in --no-stream-overlap (0 = default overlap, 1 = serialize branches to A/B reclaiming up to sm_count//4 SMs on TP1).
NANO_NO_STREAM_OVERLAP="${NANO_NO_STREAM_OVERLAP:-0}"
# Glimmer HyperFlare defaults (#588; parallel DFlash-2 supports up to 15 drafts).
# bf16 KV matches the checkpoint's unquantized KV (kv_cache_quant_algo=null) and fits 1M ctx in ~13.9 GB on 128 GB Spark;
# set GLIMMER_KV_DTYPE=fp8 for opt-in 2x-denser FP8 KV cache.
GLIMMER_KV_DTYPE="${GLIMMER_KV_DTYPE:-bf16}"
GLIMMER_FLARE_DRAFT_TOKENS="${GLIMMER_FLARE_DRAFT_TOKENS:-11}"

# Opt-in HyperFlare export/serve knobs. Empty / 0 keeps current lossless defaults.
# Prefill chunk: empty = 4096 (nano) / 2048 (glimmer). Must be a multiple of 64 (Nano vision requires >= 3136).
FLARE_PREFILL_CHUNK_SIZE="${FLARE_PREFILL_CHUNK_SIZE:-}"
# 1 = export with --language-model-only (Glimmer only; Nano's vision tower is not separable upstream). Requires re-export.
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
# Explicit persistent record selector (optional): pick any exported core record key (or .manifest.json/.path) without repeating export env vars.
FLARE_CORE_RECORD="${FLARE_CORE_RECORD:-}"
NANO_CORE_RECORD="${NANO_CORE_RECORD:-}"
GLIMMER_CORE_RECORD="${GLIMMER_CORE_RECORD:-}"
# Serve-time concurrency override (no re-export). Empty = auto (note: when an exported core has
# concurrency > 8, hyperflare-start.sh passes that value explicitly to bypass flare run's GB10 C=8 auto-cap).
FLARE_SERVE_MAX_CONCURRENCY="${FLARE_SERVE_MAX_CONCURRENCY:-}"
NANO_SERVE_MAX_CONCURRENCY="${NANO_SERVE_MAX_CONCURRENCY:-}"
GLIMMER_SERVE_MAX_CONCURRENCY="${GLIMMER_SERVE_MAX_CONCURRENCY:-}"
# Serve-time speculative draft override (no re-export; empty = use exported core's recorded draft count).
# Use FLARE_SERVE_DRAFT_TOKENS with hyperflare-start.sh; use NANO_SERVE_DRAFT_TOKENS / GLIMMER_SERVE_DRAFT_TOKENS with llama-swap-start.sh.
FLARE_SERVE_DRAFT_TOKENS="${FLARE_SERVE_DRAFT_TOKENS:-}"
NANO_SERVE_DRAFT_TOKENS="${NANO_SERVE_DRAFT_TOKENS:-}"
GLIMMER_SERVE_DRAFT_TOKENS="${GLIMMER_SERVE_DRAFT_TOKENS:-}"
# Adaptive verification at serve time: auto (default: honor exported core, which is adaptive-on) | 1/on | 0/off (--no-mtp-adaptive-verification).
FLARE_MTP_ADAPTIVE_VERIFICATION="${FLARE_MTP_ADAPTIVE_VERIFICATION:-auto}"

# Allowlisted FlashInfer b12x export env vars forwarded through systemd-run --user (empty = upstream defaults;
# unselected & ambient systemd B12X_* vars are explicitly sanitized via UnsetEnvironment=):
#   100% lossless Blackwell SM12x kernel toggles (hashed into Ignition AOT cache & canonical core manifests):
#     B12X_SM120_CONSUMER_PDL=1    -> hardware PDL launch overlap on unpromoted GEMV/DSA/Stream-K ops (0-bit math change)
#     B12X_SM120_DSMEM_SPLIT=1     -> enable 8-CTA DSMEM split-K clusters when live occupancy/SM partition allows
#     B12X_TC_GEMV_DSMEM_SPLIT=1   -> per-op TC GEMV DSMEM split-K override
#   Opt-in NON-LOSSLESS toggle (FP8 MMA paged attention; verify KLD before use):
#     B12X_TURBO_ATTN=1
#   Build parallelism knob (does not alter exported core identity; note: kernel cache dirs are configured via [paths] kernel_cache in ~/.config/flare/config.toml):
#     B12X_COMPILE_WORKERS=<N>
B12X_SM120_CONSUMER_PDL="${B12X_SM120_CONSUMER_PDL:-}"
B12X_SM120_DSMEM_SPLIT="${B12X_SM120_DSMEM_SPLIT:-}"
B12X_TC_GEMV_DSMEM_SPLIT="${B12X_TC_GEMV_DSMEM_SPLIT:-}"
B12X_TURBO_ATTN="${B12X_TURBO_ATTN:-}"
B12X_COMPILE_WORKERS="${B12X_COMPILE_WORKERS:-}"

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

_is_gb10_host() {
  local arch gpu=""
  arch="$(uname -m 2>/dev/null || true)"
  [[ "$arch" == "aarch64" || "$arch" == "arm64" ]] || return 1
  if command -v nvidia-smi >/dev/null 2>&1; then
    gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
  fi
  if [[ "$gpu" =~ (^|[^A-Za-z0-9])GB10([^A-Za-z0-9]|$) ]]; then
    return 0
  fi
  if [[ -z "$gpu" && -n "$(_detect_spark_pcores)" ]]; then
    return 0
  fi
  return 1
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
      if ! python3 - "$SPARK_CPU_AFFINITY" "${CPU_ONLINE_FILE:-/sys/devices/system/cpu/online}" <<'PY'
import os, re, sys

spec, online_path = sys.argv[1], sys.argv[2]

def parse_cpuset(text):
    cpus = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            return None
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not all(re.fullmatch(r"(0|[1-9][0-9]*)", x) for x in pieces):
                return None
            a, b = int(pieces[0]), int(pieces[1])
            if a > b:
                return None
            cpus.update(range(a, b + 1))
        else:
            if not re.fullmatch(r"(0|[1-9][0-9]*)", part):
                return None
            cpus.add(int(part))
    return cpus

req = parse_cpuset(spec)
if not req:
    sys.stderr.write(f"ERROR: Invalid SPARK_CPU_AFFINITY='{spec}' (expected auto, off, or ascending CPU list like '5-9,15-19').\n")
    sys.exit(1)

avail = None
if os.path.isfile(online_path):
    try:
        with open(online_path, "r", encoding="utf-8") as f:
            avail = parse_cpuset(f.read())
    except OSError:
        avail = None
if avail is None:
    cnt = os.cpu_count()
    if cnt and cnt > 0:
        avail = set(range(cnt))

if avail is not None:
    missing = sorted(req - avail)
    if missing:
        sys.stderr.write(f"ERROR: SPARK_CPU_AFFINITY='{spec}' references offline/nonexistent CPU(s): {missing}.\n")
        sys.exit(1)
PY
      then
        return 1
      fi
      printf '%s' "$SPARK_CPU_AFFINITY"
      ;;
  esac
}

# Resolve flare binary: explicit FLARE_BIN > recorded $FLARE_ROOT/flare-bin.path > target/dist/flare > legacy target/release/flare.
_resolve_flare_bin() {
  if [[ -n "${FLARE_BIN:-}" ]]; then
    printf '%s' "$FLARE_BIN"
    return 0
  fi
  if [[ -f "$FLARE_ROOT/flare-bin.path" ]]; then
    local recorded
    recorded="$(head -n 1 "$FLARE_ROOT/flare-bin.path" | tr -d '\r\n')"
    if [[ -n "$recorded" && -x "$recorded" ]]; then
      printf '%s' "$recorded"
      return 0
    fi
  fi
  if [[ -x "$FLARE_ROOT/hyperflare/flare-cli/target/dist/flare" ]]; then
    printf '%s' "$FLARE_ROOT/hyperflare/flare-cli/target/dist/flare"
  elif [[ -x "$FLARE_ROOT/hyperflare/flare-cli/target/release/flare" ]]; then
    printf '%s' "$FLARE_ROOT/hyperflare/flare-cli/target/release/flare"
  else
    printf '%s' "$FLARE_ROOT/hyperflare/flare-cli/target/dist/flare"
  fi
}

# Normalize optional b12x boolean toggle (matches flashinfer b12x parse_pdl_env: 0/1/true/false/yes/no/on/off).
_norm_b12x_bool() {
  local raw="$1" name="$2"
  if [[ -z "$raw" ]]; then
    return 0
  fi
  local lower
  lower="$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    1|true|yes|on)  printf '1' ;;
    0|false|no|off) printf '0' ;;
    *)
      echo "ERROR: Invalid ${name}='${raw}' (expected 0/1/true/false/yes/no/on/off)." >&2
      return 1
      ;;
  esac
}

# Validate FLARE_PREFIX_CACHE_MEMORY matching upstream selene/src/offload.rs parse_size (e.g. 0, 8G, 1.5G, 8GiB, 512M; rejects 8Gi, 1.5, 1.5B).
_validate_prefix_cache_memory() {
  local val="$1"
  [[ -n "$val" ]] || return 0
  python3 - "$val" <<'PY'
import sys
text = sys.argv[1].strip()
end = 0
while end < len(text) and (text[end].isdigit() or text[end] == "."):
    end += 1
num, suffix = text[:end], text[end:].strip()
if not num or num.count(".") > 1 or num == ".":
    sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_MEMORY='{sys.argv[1]}' (expected size like 8G, 1.5G, 8GiB, 512M, or 0).\n")
    sys.exit(1)
if suffix:
    unit = suffix[0].upper()
    tail = suffix[1:]
    if tail not in ("", "b", "B", "ib", "iB", "Ib", "IB"):
        sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_MEMORY='{sys.argv[1]}' (unsupported suffix '{suffix}'; use K/M/G/T with optional B or iB, e.g. 8G or 8GiB).\n")
        sys.exit(1)
    if unit == "B":
        if tail != "":
            sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_MEMORY='{sys.argv[1]}' (unsupported suffix '{suffix}').\n")
            sys.exit(1)
        shift = 0
    elif unit in ("K", "M", "G", "T"):
        shift = {"K": 10, "M": 20, "G": 30, "T": 40}[unit]
    else:
        sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_MEMORY='{sys.argv[1]}' (unsupported unit '{unit}').\n")
        sys.exit(1)
else:
    shift = 0
if shift == 0 and "." in num:
    sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_MEMORY='{sys.argv[1]}' (fractional values require K/M/G/T unit).\n")
    sys.exit(1)
PY
}

_prefix_cache_memory_is_positive() {
  local val="$1"
  [[ -n "$val" ]] || return 1
  python3 - "$val" <<'PY'
import sys
text = sys.argv[1].strip()
end = 0
while end < len(text) and (text[end].isdigit() or text[end] == "."):
    end += 1
num = text[:end]
sys.exit(0 if float(num) > 0.0 else 1)
PY
}

# Validate FLARE_KV_CACHE_EXTEND against upstream helios/src/runtime_core/limits.rs & memory.rs.
_validate_kv_cache_extend() {
  local val="$1"
  [[ -n "$val" ]] || return 0
  local lower
  lower="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    off|auto)
      return 0
      ;;
    ram)
      if _is_gb10_host; then
        echo "ERROR: FLARE_KV_CACHE_EXTEND=ram requires a discrete GPU and is rejected by HyperFlare on integrated/UMA GB10 (helios/src/runtime_core/memory.rs)." >&2
        return 1
      fi
      return 0
      ;;
    *)
      if [[ ! "$val" =~ ^[1-9][0-9]*[kKmM]?$ ]]; then
        echo "ERROR: Invalid FLARE_KV_CACHE_EXTEND='$val' (expected off, auto, ram [discrete GPU only], or positive token count like 512k/2M; 0 and G suffixes are rejected upstream)." >&2
        return 1
      fi
      return 0
      ;;
  esac
}

# Validate EXTRA_FLARE_ARGS using shlex.split (consistent between hyperflare-start.sh and llama-swap-start.sh).
_split_extra_flare_args() {
  local raw="${1:-}"
  [[ -n "$raw" ]] || return 0
  python3 - "$raw" <<'PY'
import shlex, sys
try:
    parts = shlex.split(sys.argv[1])
except ValueError as exc:
    sys.stderr.write(f"ERROR: Invalid EXTRA_FLARE_ARGS quoting: {exc}\n")
    sys.exit(1)
for p in parts:
    sys.stdout.buffer.write(p.encode("utf-8") + b"\0")
PY
}

# Check whether EXTRA_FLARE_ARGS (or a given prefix-cache memory size) configures a prefix-cache offload tier.
_has_prefix_cache_offload_tier() {
  local extra="${1:-}" prefix_mem="${2:-}"
  if [[ -n "$prefix_mem" ]] && _prefix_cache_memory_is_positive "$prefix_mem"; then
    return 0
  fi
  if [[ -n "$extra" ]]; then
    local tok
    while IFS= read -r -d '' tok; do
      case "$tok" in
        --prefix-cache-memory|--prefix-cache-memory=*|--prefix-cache-disk|--prefix-cache-disk=*|--prefix-cache-pool|--prefix-cache-pool=*)
          return 0
          ;;
      esac
    done < <(_split_extra_flare_args "$extra")
  fi
  return 1
}

# Validate runtime overrides against core metadata (flare inspect --json and/or recorded manifest) BEFORE stopping live services.
_validate_runtime_core_compat() {
  local flare_bin="$1" package_path="$2" manifest_path="$3" rec_conc="$4" rec_mtp="$5" model_hint="$6" req_conc="$7" req_drafts="$8" adaptive_mode="$9" kv_codec="${10}"
  python3 - "$flare_bin" "$package_path" "$manifest_path" "$rec_conc" "$rec_mtp" "$model_hint" "$req_conc" "$req_drafts" "$adaptive_mode" "$kv_codec" <<'PY'
import json, os, subprocess, sys

flare_bin, pkg, manifest_path, rec_conc, rec_mtp, model_hint, req_conc_s, req_drafts_s, adaptive_mode, kv_codec = sys.argv[1:]
req_conc = int(req_conc_s) if req_conc_s else None
req_drafts = int(req_drafts_s) if req_drafts_s != "" else None

manifest = {}
if manifest_path and os.path.isfile(manifest_path):
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                manifest = loaded
    except Exception:
        manifest = {}

inspect_data = None
if flare_bin and os.path.isfile(pkg):
    try:
        proc = subprocess.run(
            [flare_bin, "inspect", pkg, "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, dict) and ("model" in parsed or "speculation" in parsed or "ranks" in parsed):
                inspect_data = parsed
    except Exception:
        inspect_data = None

# 1. Concurrency check
max_active = None
if inspect_data and isinstance(inspect_data.get("model"), dict):
    ma = inspect_data["model"].get("max_active")
    if isinstance(ma, int) and ma > 0:
        max_active = ma
if max_active is None and isinstance(manifest.get("max_concurrency"), int) and manifest["max_concurrency"] > 0:
    max_active = manifest["max_concurrency"]
if max_active is None and rec_conc.isdigit() and int(rec_conc) > 0:
    max_active = int(rec_conc)

if req_conc is not None and max_active is not None and req_conc > max_active:
    sys.stderr.write(
        f"ERROR: Requested serve concurrency ({req_conc}) exceeds this core's captured maximum ({max_active}). "
        f"Re-export with FLARE_MAX_CONCURRENCY>={req_conc} or lower serve concurrency.\n"
    )
    sys.exit(1)

# 2. Draft depth & ordinary execution graph check
max_captured_drafts = None
captured_depths = None
has_ordinary = None

if inspect_data:
    spec = inspect_data.get("speculation") if isinstance(inspect_data.get("speculation"), dict) else {}
    widths = [int(w) for w in (spec.get("widths") or []) if isinstance(w, int)]
    depths_raw = spec.get("captured_draft_depths") or []
    depths = [int(d["draft_tokens"]) for d in depths_raw if isinstance(d, dict) and isinstance(d.get("draft_tokens"), int)]
    ranks = inspect_data.get("ranks") or []
    exec_graphs = []
    if ranks and isinstance(ranks[0], dict) and isinstance(ranks[0].get("execution_graphs"), list):
        exec_graphs = ranks[0]["execution_graphs"]
    if exec_graphs:
        has_ordinary = any(
            isinstance(g, dict) and g.get("kind") == "decode" and g.get("speculation_enabled") is False
            for g in exec_graphs
        )
        if not depths:
            depths = sorted({
                int(g["draft_tokens"])
                for g in exec_graphs
                if isinstance(g, dict) and isinstance(g.get("draft_tokens"), int) and g["draft_tokens"] > 0
            })
    if depths:
        captured_depths = sorted(set(depths))
        max_captured_drafts = max(captured_depths)
    elif widths:
        max_captured_drafts = max(max(widths) - 1, 0)
        captured_depths = sorted({w - 1 for w in widths if w > 1})
    else:
        max_captured_drafts = 0
        captured_depths = []
        if has_ordinary is None:
            has_ordinary = True

if max_captured_drafts is None:
    rec_k = manifest.get("draft_tokens") if isinstance(manifest.get("draft_tokens"), int) else (int(rec_mtp) if rec_mtp.isdigit() else None)
    if rec_k is not None:
        max_captured_drafts = rec_k
        include_no_mtp = bool(manifest.get("include_no_mtp", False))
        has_ordinary = (rec_k == 0) or include_no_mtp
        eff_model = manifest.get("model") or model_hint
        if rec_k == 0:
            captured_depths = []
        elif eff_model == "glimmer":
            captured_depths = [rec_k]
        else:
            # Nano captures adaptive widths up to k (at k=7: widths 1,2,3,4,5,8 -> depths 1,2,3,4,7)
            captured_depths = sorted({d for d in (1, 2, 3, 4, rec_k) if 0 < d <= rec_k})

if has_ordinary is None and manifest:
    rec_k = manifest.get("draft_tokens")
    if isinstance(rec_k, int):
        has_ordinary = (rec_k == 0) or bool(manifest.get("include_no_mtp", False))

if req_drafts is not None:
    if req_drafts == 0:
        if has_ordinary is False:
            sys.stderr.write(
                "ERROR: Requested draft tokens = 0, but this core is MTP-only (no ordinary W=1 decode graphs captured). "
                "Re-export with draft tokens = 0 or --include-no-mtp.\n"
            )
            sys.exit(1)
    else:
        if max_captured_drafts is not None and req_drafts > max_captured_drafts:
            sys.stderr.write(
                f"ERROR: Requested draft tokens ({req_drafts}) exceeds this core's captured maximum ({max_captured_drafts}).\n"
            )
            sys.exit(1)
        if captured_depths is not None:
            if not any(0 < d <= req_drafts for d in captured_depths):
                sys.stderr.write(
                    f"ERROR: No captured speculative graph fits requested draft tokens ({req_drafts}); "
                    f"captured draft depths are {captured_depths}.\n"
                )
                sys.exit(1)
            eff_model = manifest.get("model") or model_hint
            if eff_model == "glimmer" and req_drafts not in captured_depths:
                sys.stderr.write(
                    f"ERROR: Requested Glimmer draft tokens ({req_drafts}) is not captured in this core "
                    f"(captured draft depths: {captured_depths}; Glimmer exports capture only {{0, k}}).\n"
                )
                sys.exit(1)
    if adaptive_mode in ("1", "on", "0", "off") and max_captured_drafts == 0:
        sys.stderr.write(
            f"ERROR: FLARE_MTP_ADAPTIVE_VERIFICATION={adaptive_mode} requires a core captured with speculation (this core has draft tokens = 0).\n"
        )
        sys.exit(1)

# 3. GPU KV codec vs --no-gpu-kv-codec export compatibility
if kv_codec == "gpu" and manifest.get("no_gpu_kv_codec") is True:
    sys.stderr.write(
        "ERROR: FLARE_LOSSLESS_KV_COMPRESSION=gpu cannot be used with a core exported with --no-gpu-kv-codec. "
        "Re-export with FLARE_NO_GPU_KV_CODEC=0 or use FLARE_LOSSLESS_KV_COMPRESSION=off|cpu.\n"
    )
    sys.exit(1)
PY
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

_nano_mode_default_k() {
  case "$FLARE_MODE" in
    OPT1)  printf '5' ;;
    OPT2a) printf '3' ;;
    OPT3)  printf '7' ;;
    *)
      echo "ERROR: Unknown FLARE_MODE='$FLARE_MODE' (expected OPT1, OPT2a, or OPT3)." >&2
      return 1
      ;;
  esac
}

_nano_export_draft_tokens() {
  local def_k k
  def_k="$(_nano_mode_default_k)" || return 1
  k="${NANO_FLARE_DRAFT_TOKENS:-${MTP_DRAFT_TOKENS:-$def_k}}"
  if ! _is_uint "$k" || (( k > 7 )); then
    echo "ERROR: Invalid Nano draft token count '$k' (expected canonical integer 0..7 in NANO_FLARE_DRAFT_TOKENS / MTP_DRAFT_TOKENS)." >&2
    return 1
  fi
  printf '%s' "$k"
}

_glimmer_export_draft_tokens() {
  local k="$GLIMMER_FLARE_DRAFT_TOKENS"
  if ! _is_uint "$k" || (( k > 15 )); then
    echo "ERROR: Invalid GLIMMER_FLARE_DRAFT_TOKENS='$k' (expected canonical integer 0..15)." >&2
    return 1
  fi
  printf '%s' "$k"
}

# Cached probe of installed ignition capabilities so auto-resolved flags enter the canonical manifest/key consistently.
_IGN_TOP_HELP_CACHED=""
_IGN_TOP_HELP_DONE=0
_IGN_NANO_HELP_CACHED=""
_IGN_NANO_HELP_DONE=0

_flare_get_ignition_top_help() {
  if (( _IGN_TOP_HELP_DONE == 0 )); then
    local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
    if [[ -x "$ign" ]]; then
      _IGN_TOP_HELP_CACHED="$("$ign" export --help 2>&1 || true)"
    fi
    _IGN_TOP_HELP_DONE=1
  fi
  printf '%s' "$_IGN_TOP_HELP_CACHED"
}

_flare_get_ignition_nano_help() {
  if (( _IGN_NANO_HELP_DONE == 0 )); then
    local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
    if [[ -x "$ign" ]]; then
      _IGN_NANO_HELP_CACHED="$("$ign" export nemochonk-nano --help 2>&1 || true)"
    fi
    _IGN_NANO_HELP_DONE=1
  fi
  printf '%s' "$_IGN_NANO_HELP_CACHED"
}

_flare_effective_no_gpu_kv_codec() {
  case "$FLARE_NO_GPU_KV_CODEC" in
    1|on)  printf '1' ;;
    0|off) printf '0' ;;
    auto)
      local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
      if [[ -x "$ign" ]]; then
        local h
        h="$(_flare_get_ignition_top_help)"
        if grep -Fq -- "--no-gpu-kv-codec" <<< "$h"; then
          printf '1'
        else
          printf '0'
        fi
      else
        printf 'auto'
      fi
      ;;
    *)
      echo "ERROR: Unknown FLARE_NO_GPU_KV_CODEC='$FLARE_NO_GPU_KV_CODEC' (expected auto, 1/on, or 0/off)." >&2
      return 1
      ;;
  esac
}

_flare_effective_nano_lm_head() {
  case "$FLARE_LM_HEAD_QUANT" in
    bf12) printf 'bf12' ;;
    off)  printf 'bf16' ;;
    auto)
      local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
      if [[ -x "$ign" ]]; then
        local h
        h="$(_flare_get_ignition_nano_help)"
        if grep -Fq -- "--lm-head-quantization" <<< "$h"; then
          printf 'bf12'
        else
          printf 'bf16'
        fi
      else
        printf 'auto'
      fi
      ;;
    *)
      echo "ERROR: Unknown FLARE_LM_HEAD_QUANT='$FLARE_LM_HEAD_QUANT' (expected auto, bf12, or off)." >&2
      return 1
      ;;
  esac
}

_flare_effective_nano_expert_scale() {
  if [[ -n "$NANO_MOE_W2_COMPACT" ]]; then
    printf 'w2-%s' "$NANO_MOE_W2_COMPACT"
    return 0
  fi
  case "$FLARE_EXPERT_SCALE_COMPRESSION" in
    csf|native) printf '%s' "$FLARE_EXPERT_SCALE_COMPRESSION" ;;
    off)        printf 'native' ;;
    auto)
      local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
      if [[ -x "$ign" ]]; then
        local h
        h="$(_flare_get_ignition_nano_help)"
        if grep -Fq -- "--expert-scale-compression" <<< "$h"; then
          printf 'csf'
        else
          printf 'native'
        fi
      else
        printf 'auto'
      fi
      ;;
    *)
      echo "ERROR: Unknown FLARE_EXPERT_SCALE_COMPRESSION='$FLARE_EXPERT_SCALE_COMPRESSION' (expected auto, csf, native, or off)." >&2
      return 1
      ;;
  esac
}

# Build canonical JSON manifest of all export-affecting inputs (hashed into the core record key so distinct exports never collide).
_flare_core_manifest_json() {
  local model="$1"
  local eff_no_gpu_kv pdl_norm dsmem_norm gemv_dsmem_norm
  eff_no_gpu_kv="$(_flare_effective_no_gpu_kv_codec)" || return 1
  pdl_norm="$(_norm_b12x_bool "$B12X_SM120_CONSUMER_PDL" "B12X_SM120_CONSUMER_PDL")" || return 1
  dsmem_norm="$(_norm_b12x_bool "$B12X_SM120_DSMEM_SPLIT" "B12X_SM120_DSMEM_SPLIT")" || return 1
  gemv_dsmem_norm="$(_norm_b12x_bool "$B12X_TC_GEMV_DSMEM_SPLIT" "B12X_TC_GEMV_DSMEM_SPLIT")" || return 1
  case "$B12X_TURBO_ATTN" in
    ""|0|1) ;;
    *)
      echo "ERROR: Invalid B12X_TURBO_ATTN='$B12X_TURBO_ATTN' (expected empty, 0, or 1)." >&2
      return 1
      ;;
  esac
  if [[ "$model" == "nano" ]]; then
    local nano_k eff_lmh eff_esc eff_dhead chunk
    nano_k="$(_nano_export_draft_tokens)" || return 1
    eff_lmh="$(_flare_effective_nano_lm_head)" || return 1
    eff_esc="$(_flare_effective_nano_expert_scale)" || return 1
    if (( nano_k == 0 )); then
      eff_dhead="none"
    else
      eff_dhead="${DRAFT_HEAD_QUANT:-none}"
    fi
    chunk="${FLARE_PREFILL_CHUNK_SIZE:-4096}"
    python3 - \
      "$NANO_HF_REPO" "$NANO_HF_REVISION" "$NANO_MODEL_DIR" \
      "$FLARE_MODE" "$nano_k" "$eff_dhead" "$eff_lmh" "$eff_esc" \
      "$NANO_MOE_W2_COMPACT" "$NANO_DENSE_QUANT" "$NANO_PACKED_PREFILL" "$NANO_MIXED_PREFILL" "$NANO_MTP_LOCAL_WINDOW" "$NANO_NO_STREAM_OVERLAP" \
      "$FLARE_MAX_CONCURRENCY" "$FLARE_IMAGE_CONCURRENCY" "$chunk" "$FLARE_SPEC_TOKEN_CAPACITY" "$FLARE_INCLUDE_NO_MTP" \
      "$FLARE_AUTOTUNE_EFFORT" "$FLARE_LOCK_GPU_CLOCKS" "$eff_no_gpu_kv" \
      "$pdl_norm" "$dsmem_norm" "$gemv_dsmem_norm" "$B12X_TURBO_ATTN" <<'PY'
import json, sys
(hf_repo, hf_rev, model_dir, mode, k, dhead, lmh, esc,
 w2c, dense, packed, mixed, mtpw, noso, max_c, img_c, chunk, cap, inc_nomtp,
 autotune, lock_clk, no_gpu_kv, pdl, dsmem, gdsmem, turbo) = sys.argv[1:]
k_i = int(k)
turbo_on = (turbo == "1")
lossless_target = (mode == "OPT1" and dense == "" and w2c in ("", "e4m1") and not turbo_on)
b12x_env = {}
if pdl != "": b12x_env["B12X_SM120_CONSUMER_PDL"] = pdl
if dsmem != "": b12x_env["B12X_SM120_DSMEM_SPLIT"] = dsmem
if gdsmem != "": b12x_env["B12X_TC_GEMV_DSMEM_SPLIT"] = gdsmem
if turbo_on: b12x_env["B12X_TURBO_ATTN"] = "1"
obj = {
    "schema": 1,
    "model": "nano",
    "hf_repo": hf_repo,
    "hf_revision": hf_rev,
    "model_dir": model_dir,
    "flare_mode": mode,
    "draft_tokens": k_i,
    "draft_head_quant": dhead,
    "lm_head_quant": lmh,
    "expert_scale_compression": esc,
    "moe_w2_compact": w2c,
    "dense_quant": dense,
    "packed_prefill": packed == "1",
    "mixed_prefill": mixed == "1",
    "mtp_local_window": int(mtpw) if mtpw.isdigit() else None,
    "no_stream_overlap": noso == "1",
    "language_model_only": False,
    "max_concurrency": int(max_c),
    "image_concurrency": int(img_c),
    "prefill_chunk_size": int(chunk),
    "spec_token_capacity": int(cap),
    "include_no_mtp": inc_nomtp == "1",
    "autotune_effort": autotune,
    "lock_gpu_clocks": lock_clk == "1",
    "no_gpu_kv_codec": (True if no_gpu_kv == "1" else (False if no_gpu_kv == "0" else "auto")),
    "b12x_env": b12x_env,
    "lossless_target": lossless_target,
    "lossless_kv": True,
}
print(json.dumps(obj, sort_keys=True, separators=(",", ":")))
PY
  elif [[ "$model" == "glimmer" ]]; then
    local glimmer_k chunk
    glimmer_k="$(_glimmer_export_draft_tokens)" || return 1
    chunk="${FLARE_PREFILL_CHUNK_SIZE:-2048}"
    python3 - \
      "$GLIMMER_HF_REPO" "$GLIMMER_HF_REVISION" "$GLIMMER_MODEL_DIR" \
      "$GLIMMER_KV_DTYPE" "$glimmer_k" \
      "$GLIMMER_ASSISTANT_REPO" "$GLIMMER_ASSISTANT_REVISION" "$GLIMMER_ASSISTANT_DIR" \
      "$GLIMMER_DRAFT_HEAD_QUANT" "$GLIMMER_DRAFT_BODY_QUANT" "$FLARE_SPEC_GRAPH_BUDGET" \
      "$FLARE_LANGUAGE_MODEL_ONLY" "$FLARE_MAX_CONCURRENCY" "$FLARE_IMAGE_CONCURRENCY" "$chunk" "$FLARE_SPEC_TOKEN_CAPACITY" "$FLARE_INCLUDE_NO_MTP" \
      "$FLARE_AUTOTUNE_EFFORT" "$FLARE_LOCK_GPU_CLOCKS" "$eff_no_gpu_kv" \
      "$pdl_norm" "$dsmem_norm" "$gemv_dsmem_norm" "$B12X_TURBO_ATTN" <<'PY'
import json, sys
(hf_repo, hf_rev, model_dir, kv_dtype, k, asst_repo, asst_rev, asst_dir,
 dhead, dbody, gbudget, text_only, max_c, img_c, chunk, cap, inc_nomtp,
 autotune, lock_clk, no_gpu_kv, pdl, dsmem, gdsmem, turbo) = sys.argv[1:]
k_i = int(k)
is_text = text_only == "1"
turbo_on = (turbo == "1")
b12x_env = {}
if pdl != "": b12x_env["B12X_SM120_CONSUMER_PDL"] = pdl
if dsmem != "": b12x_env["B12X_SM120_DSMEM_SPLIT"] = dsmem
if gdsmem != "": b12x_env["B12X_TC_GEMV_DSMEM_SPLIT"] = gdsmem
if turbo_on: b12x_env["B12X_TURBO_ATTN"] = "1"
obj = {
    "schema": 1,
    "model": "glimmer",
    "hf_repo": hf_repo,
    "hf_revision": hf_rev,
    "model_dir": model_dir,
    "kv_dtype": kv_dtype,
    "draft_tokens": k_i,
    "assistant_repo": asst_repo if k_i > 0 else "",
    "assistant_revision": asst_rev if k_i > 0 else "",
    "assistant_dir": asst_dir if k_i > 0 else "",
    "draft_head_quant": dhead if k_i > 0 else "",
    "draft_body_quant": dbody if k_i > 0 else "",
    "spec_graph_budget": int(gbudget) if (k_i > 0 and gbudget.isdigit()) else None,
    "language_model_only": is_text,
    "max_concurrency": int(max_c),
    "image_concurrency": None if is_text else int(img_c),
    "prefill_chunk_size": int(chunk),
    "spec_token_capacity": int(cap),
    "include_no_mtp": inc_nomtp == "1",
    "autotune_effort": autotune,
    "lock_gpu_clocks": lock_clk == "1",
    "no_gpu_kv_codec": (True if no_gpu_kv == "1" else (False if no_gpu_kv == "0" else "auto")),
    "b12x_env": b12x_env,
    "lossless_target": not turbo_on,
    "lossless_kv": kv_dtype == "bf16",
}
print(json.dumps(obj, sort_keys=True, separators=(",", ":")))
PY
  else
    echo "ERROR: _flare_core_manifest_json expected nano or glimmer, got '$model'." >&2
    return 1
  fi
}

_flare_core_record_key_for() {
  local model="$1"
  local manifest_json h prefix
  manifest_json="$(_flare_core_manifest_json "$model")" || return 1
  h="$(_short_hash "$manifest_json" 10)"
  if [[ "$model" == "nano" ]]; then
    prefix="nano-${FLARE_MODE}"
  else
    prefix="glimmer-${GLIMMER_KV_DTYPE}"
  fi
  printf '%s-%s' "$prefix" "$h"
}

# Legacy baseline key compatibility (pre-manifest records such as core-nano-OPT1.path / core-glimmer-fp8.path).
_flare_legacy_baseline_key_for() {
  local model="$1"
  if [[ "$FLARE_MAX_CONCURRENCY" != "4" || "$FLARE_IMAGE_CONCURRENCY" != "2" || "$FLARE_SPEC_TOKEN_CAPACITY" != "64" || "$FLARE_INCLUDE_NO_MTP" != "0" || "$FLARE_AUTOTUNE_EFFORT" != "audit" || "$FLARE_LOCK_GPU_CLOCKS" != "0" || "$FLARE_LANGUAGE_MODEL_ONLY" != "0" || -n "$FLARE_PREFILL_CHUNK_SIZE" || -n "$B12X_SM120_CONSUMER_PDL" || -n "$B12X_SM120_DSMEM_SPLIT" || -n "$B12X_TC_GEMV_DSMEM_SPLIT" || "$B12X_TURBO_ATTN" == "1" ]]; then
    return 1
  fi
  if [[ "$FLARE_NO_GPU_KV_CODEC" != "auto" && "$FLARE_NO_GPU_KV_CODEC" != "0" && "$FLARE_NO_GPU_KV_CODEC" != "off" ]]; then
    return 1
  fi
  if [[ "$model" == "nano" ]]; then
    local def_k k
    def_k="$(_nano_mode_default_k)" || return 1
    k="$(_nano_export_draft_tokens)" || return 1
    if [[ "$NANO_HF_REPO" != "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored" || -n "$NANO_HF_REVISION" || "$k" != "$def_k" || "$DRAFT_HEAD_QUANT" != "nvfp4" || "$FLARE_LM_HEAD_QUANT" != "auto" || "$FLARE_EXPERT_SCALE_COMPRESSION" != "auto" || -n "$NANO_MOE_W2_COMPACT" || -n "$NANO_DENSE_QUANT" || "$NANO_PACKED_PREFILL" != "0" || "$NANO_MIXED_PREFILL" != "0" || -n "$NANO_MTP_LOCAL_WINDOW" || "$NANO_NO_STREAM_OVERLAP" != "0" ]]; then
      return 1
    fi
    printf 'nano-%s' "$FLARE_MODE"
    return 0
  elif [[ "$model" == "glimmer" ]]; then
    local k
    k="$(_glimmer_export_draft_tokens)" || return 1
    if [[ "$GLIMMER_HF_REPO" != "satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated" || -n "$GLIMMER_HF_REVISION" || "$k" != "11" || "$GLIMMER_ASSISTANT_REPO" != "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant" || -n "$GLIMMER_ASSISTANT_REVISION" || -n "$GLIMMER_DRAFT_HEAD_QUANT" || -n "$GLIMMER_DRAFT_BODY_QUANT" || -n "$FLARE_SPEC_GRAPH_BUDGET" ]]; then
      return 1
    fi
    printf 'glimmer-%s' "$GLIMMER_KV_DTYPE"
    return 0
  fi
  return 1
}

# Resolve an explicit record key (e.g. nano-OPT1-a1b2c3d4e5) or canonical computed key (with explicit legacy baseline fallback).
# Sets RESOLVED_RECORD_KEY, RESOLVED_CORE_PATH, RESOLVED_MANIFEST_PATH, RESOLVED_MTP_PATH, RESOLVED_CONC_PATH.
_flare_resolve_record_files() {
  local model="$1" explicit_rec="${2:-}"
  RESOLVED_RECORD_KEY=""
  RESOLVED_CORE_PATH=""
  RESOLVED_MANIFEST_PATH=""
  RESOLVED_MTP_PATH=""
  RESOLVED_CONC_PATH=""

  if [[ -n "$explicit_rec" ]]; then
    local key="$explicit_rec"
    if [[ -f "$explicit_rec" && "$explicit_rec" == *.path ]]; then
      local base
      base="$(basename "$explicit_rec" .path)"
      key="${base#core-}"
    elif [[ -f "$explicit_rec" && "$explicit_rec" == *.manifest.json ]]; then
      local base
      base="$(basename "$explicit_rec" .manifest.json)"
      key="${base#core-}"
    fi
    RESOLVED_RECORD_KEY="$key"
    RESOLVED_MANIFEST_PATH="$FLARE_ROOT/core-${key}.manifest.json"
    RESOLVED_MTP_PATH="$FLARE_ROOT/core-${key}.mtp"
    RESOLVED_CONC_PATH="$FLARE_ROOT/core-${key}.concurrency"
    if [[ -f "$FLARE_ROOT/core-${key}.path" ]]; then
      local p
      p="$(head -n 1 "$FLARE_ROOT/core-${key}.path" | tr -d '\r\n')"
      if [[ -n "$p" && -f "$p" ]]; then
        RESOLVED_CORE_PATH="$p"
      fi
    fi
    return 0
  fi

  local key
  key="$(_flare_core_record_key_for "$model")" || return 1
  RESOLVED_RECORD_KEY="$key"
  RESOLVED_MANIFEST_PATH="$FLARE_ROOT/core-${key}.manifest.json"
  RESOLVED_MTP_PATH="$FLARE_ROOT/core-${key}.mtp"
  RESOLVED_CONC_PATH="$FLARE_ROOT/core-${key}.concurrency"
  if [[ -f "$FLARE_ROOT/core-${key}.path" ]]; then
    local p
    p="$(head -n 1 "$FLARE_ROOT/core-${key}.path" | tr -d '\r\n')"
    if [[ -n "$p" && -f "$p" ]]; then
      RESOLVED_CORE_PATH="$p"
      return 0
    fi
  fi

  local legacy_key
  if legacy_key="$(_flare_legacy_baseline_key_for "$model" 2>/dev/null)" && [[ -f "$FLARE_ROOT/core-${legacy_key}.path" ]]; then
    local lp
    lp="$(head -n 1 "$FLARE_ROOT/core-${legacy_key}.path" | tr -d '\r\n')"
    if [[ -n "$lp" && -f "$lp" ]]; then
      echo "[INFO] Falling back to legacy core record '${legacy_key}' ($FLARE_ROOT/core-${legacy_key}.path); re-export to generate canonical manifest '${key}'." >&2
      RESOLVED_RECORD_KEY="$legacy_key"
      RESOLVED_CORE_PATH="$lp"
      RESOLVED_MANIFEST_PATH="$FLARE_ROOT/core-${legacy_key}.manifest.json"
      RESOLVED_MTP_PATH="$FLARE_ROOT/core-${legacy_key}.mtp"
      RESOLVED_CONC_PATH="$FLARE_ROOT/core-${legacy_key}.concurrency"
    fi
  fi
  return 0
}

# Optional llama-swap on-demand model auto-swapper (wraps exported HyperFlare cores on :8000/v1)
LLAMA_SWAP_SERVICE="${LLAMA_SWAP_SERVICE:-spark-llama-swap}"
LLAMA_SWAP_VERSION="${LLAMA_SWAP_VERSION:-}"
LLAMA_SWAP_START_PORT="${LLAMA_SWAP_START_PORT:-10001}"
LLAMA_SWAP_TTL="${LLAMA_SWAP_TTL:-0}"
LLAMA_SWAP_PRELOAD="${LLAMA_SWAP_PRELOAD:-nano}"
