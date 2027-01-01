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
          _raw_dq="${BASH_REMATCH[1]}"
          _out="" _i=0 _len=${#_raw_dq}
          while (( _i < _len )); do
            _ch="${_raw_dq:_i:1}"
            if [[ "$_ch" == "\\" && $(( _i + 1 )) -lt _len ]]; then
              _next="${_raw_dq:_i+1:1}"
              case "$_next" in
                \"|\\|\$) _out+="$_next" ;;
                *)        _out+="\\$_next" ;;
              esac
              _i=$(( _i + 2 ))
            elif [[ "$_ch" == "\$" && "${_raw_dq:_i:5}" == '$HOME' && ( $(( _i + 5 )) -eq _len || ! "${_raw_dq:_i+5:1}" =~ [A-Za-z0-9_] ) ]]; then
              _out+="$HOME"
              _i=$(( _i + 5 ))
            elif [[ "$_ch" == "\$" && "${_raw_dq:_i:7}" == '${HOME}' ]]; then
              _out+="$HOME"
              _i=$(( _i + 7 ))
            else
              _out+="$_ch"
              _i=$(( _i + 1 ))
            fi
          done
          _v="$_out"
          unset _raw_dq _out _i _len _ch _next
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
  local p="$1"
  if [[ "$p" == "~" ]]; then
    p="$HOME"
  elif [[ "$p" == "~/"* ]]; then
    p="$HOME/${p#\~/}"
  fi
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

# Bounded unsigned decimal integer check (guards against bash 64-bit arithmetic overflow on huge digit strings).
_uint_in_range() {
  local val="$1" min="$2" max="$3"
  _is_uint "$val" || return 1
  (( ${#val} <= 9 )) || return 1
  (( val >= min && val <= max ))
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
NANO_SERVED_NAME="${NANO_SERVED_NAME-nemochonk-nano}"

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
GLIMMER_SERVED_NAME="${GLIMMER_SERVED_NAME-muse-glimmer-1.5}"

# Resolve active model variables (for single-model scripts)
case "$MODEL" in
  nano)
    ACTIVE_HF_REPO="$NANO_HF_REPO"
    ACTIVE_MODEL_DIR="$NANO_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME-$NANO_SERVED_NAME}"
    ;;
  glimmer)
    ACTIVE_HF_REPO="$GLIMMER_HF_REPO"
    ACTIVE_MODEL_DIR="$GLIMMER_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME-$GLIMMER_SERVED_NAME}"
    ;;
  all)
    # Valid only for scripts/download.sh; individual serve scripts reject MODEL=all.
    ACTIVE_HF_REPO="$NANO_HF_REPO"
    ACTIVE_MODEL_DIR="$NANO_MODEL_DIR"
    ACTIVE_SERVED_NAME="${SERVED_MODEL_NAME-$NANO_SERVED_NAME}"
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
# Optional local-inference-lab/flashinfer git ref & PR numbers (empty = use recipes-pinned flashinfer-python).
FLASHINFER_REF="${FLASHINFER_REF:-}"
FLASHINFER_PR_NUMBERS="${FLASHINFER_PR_NUMBERS:-}"
# 0 (default) = keep flashinfer-python fresh when RECIPES_REF=main even if HYPERFLARE_PR_NUMBERS is set; 1 = skip.
FLARE_SKIP_FLASHINFER_UPGRADE="${FLARE_SKIP_FLASHINFER_UPGRADE:-0}"
FLARE_MODE="${FLARE_MODE:-OPT1}"
# Empty = HyperFlare auto/greedy allocator (retains ~8 GiB host OS reserve on 119.7 GiB GB10; e.g. -10G for extra cushion).
FLARE_MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-}"
# Rust & C/C++ compiler flags for flare-cli (--profile dist adds thin LTO + codegen-units=1; set "" to disable native tuning).
FLARE_RUSTFLAGS="${FLARE_RUSTFLAGS--C target-cpu=native}"
_flare_default_c_arch=""
case "$(uname -m 2>/dev/null || true)" in
  aarch64|arm64) _flare_default_c_arch="-mcpu=native" ;;
  x86_64|amd64)  _flare_default_c_arch="-march=native" ;;
esac
FLARE_CFLAGS="${FLARE_CFLAGS-$_flare_default_c_arch}"
FLARE_CXXFLAGS="${FLARE_CXXFLAGS-$_flare_default_c_arch}"
unset _flare_default_c_arch
# Cargo dist/release LTO mode: thin (default, fast link) or fat (whole-program cross-crate LTO; never sets panic=abort).
FLARE_LTO="${FLARE_LTO:-thin}"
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
# Also capture ordinary MTP-disabled (W=1) execution graphs so serve-time draft tokens = 0 works (0|1).
FLARE_INCLUDE_NO_MTP="${FLARE_INCLUDE_NO_MTP:-0}"
# Reclaim 8 SMs reserved for GPU KV codec on GB10 R580 (NVIDIA/hyperflare-inference#1302):
#   auto (enable when installed ignition supports --no-gpu-kv-codec) | 1/on | 0/off.
FLARE_NO_GPU_KV_CODEC="${FLARE_NO_GPU_KV_CODEC:-auto}"
# Serve-time KV codec / UMA extend settings (passed when supported by flare run):
#   off keeps GPU KV codec off so it never competes for SMs on 48-SM GB10.
FLARE_LOSSLESS_KV_COMPRESSION="${FLARE_LOSSLESS_KV_COMPRESSION:-off}"
FLARE_KV_CACHE_EXTEND="${FLARE_KV_CACHE_EXTEND:-}"
# Serve-time host RAM prefix-cache budget (empty = upstream default; accepts parse_size units like 8G, 1.5G, 8GiB, 512M, or 0).
# NOTE (GB10 UMA): Pair FLARE_PREFIX_CACHE_MEMORY with FLARE_LOSSLESS_KV_COMPRESSION=cpu (2-3x lossless ZKV1 on CPU, 0 GPU SMs)
# or use FLARE_PREFIX_CACHE_DISK on NVMe — uncompressed RAM offload subtracts directly from GB10 on-GPU KV cache (memory.rs:4215).
FLARE_PREFIX_CACHE_MEMORY="${FLARE_PREFIX_CACHE_MEMORY:-}"
# Serve-time NVMe disk prefix cache (io_uring + O_DIRECT; survives restarts & llama-swap Nano<->Glimmer swaps without stealing UMA KV):
FLARE_PREFIX_CACHE_DISK="${FLARE_PREFIX_CACHE_DISK:-}"
FLARE_PREFIX_CACHE_DISK_LIMIT="${FLARE_PREFIX_CACHE_DISK_LIMIT:-}"
# Drain DRAM/prefix cache to disk/pool on shutdown (on, off, 0, or duration like 30s/2m; emitted with '=' per cli.rs:1866).
FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN="${FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN:-}"
# Expire host/disk prefix-cache records since last use (off or duration like 24h).
FLARE_PREFIX_CACHE_MAX_AGE="${FLARE_PREFIX_CACHE_MAX_AGE:-}"
# Shared KV cache capacity override (empty = upstream auto; auto|memory|context|concurrency|<positive token count>).
FLARE_KV_CACHE_LIMIT="${FLARE_KV_CACHE_LIMIT:-}"
# Native CUDA VMM Level-2 idle sleep (empty/off, or whole-second duration >= 1s like 10m/300s; Level 2 auto-selected on GB10 UMA).
FLARE_SLEEP_ON_IDLE="${FLARE_SLEEP_ON_IDLE:-}"
# Auto-wake sleeping server on incoming request (empty = upstream default, 1/on = --wake-on-request, 0/off = --no-wake-on-request).
FLARE_WAKE_ON_REQUEST="${FLARE_WAKE_ON_REQUEST:-}"
# mDNS LAN advertisement (0 = pass --no-advertise when supported to avoid idle mdns-sd multicast threads; 1 = advertise).
FLARE_ADVERTISE="${FLARE_ADVERTISE:-0}"
# Trim glibc per-thread malloc arenas on 20-core GB10 UMA (1 = MALLOC_ARENA_MAX=4 + 64 KiB mmap/trim thresholds; 0 = glibc defaults).
SPARK_MALLOC_TRIM="${SPARK_MALLOC_TRIM:-1}"
# Nano-specific export draft count (takes precedence over legacy MTP_DRAFT_TOKENS; decoupled from Glimmer).
NANO_FLARE_DRAFT_TOKENS="${NANO_FLARE_DRAFT_TOKENS:-}"
# Nano opt-in --no-stream-overlap (0|1; serializes branches to A/B reclaiming conditional sm_count//4 overlap SMs on TP1).
NANO_NO_STREAM_OVERLAP="${NANO_NO_STREAM_OVERLAP:-0}"
# Allowlisted FlashInfer b12x export env vars forwarded through systemd-run --user (hashed into canonical manifests):
#   Lossless global SM12x toggles: B12X_SM120_CONSUMER_PDL, B12X_SM120_DSMEM_SPLIT, B12X_TC_GEMV_DSMEM_SPLIT
#   Lossless granular per-op PDL:  B12X_NVFP4_TC_GEMV_PDL, B12X_MXFP8_TC_GEMV_PDL, B12X_WO_TC_GEMV_PDL,
#                                  B12X_BF16_GEMV_PDL, B12X_DSA_INDEXER_PDL, B12X_WARP_HIST_TOPK_PDL,
#                                  B12X_PREFILL_128X256_PDL, B12X_SITU_MOE_PDL, B12X_SPEC_FUSE_PDL
#   Lossless SM121 DSA / dense / paged tuning: B12X_FUSED_FP8_PREFILL, B12X_DENSE_ATOM_24,
#                                  B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES, B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES
#   Opt-in NON-LOSSLESS toggle:    B12X_TURBO_ATTN (FP8 MMA paged attention; verify KLD before use)
#   Compile concurrency:           B12X_COMPILE_WORKERS (does not affect generated kernels)
B12X_SM120_CONSUMER_PDL="${B12X_SM120_CONSUMER_PDL:-}"
B12X_SM120_DSMEM_SPLIT="${B12X_SM120_DSMEM_SPLIT:-}"
B12X_TC_GEMV_DSMEM_SPLIT="${B12X_TC_GEMV_DSMEM_SPLIT:-}"
B12X_NVFP4_TC_GEMV_PDL="${B12X_NVFP4_TC_GEMV_PDL:-}"
B12X_MXFP8_TC_GEMV_PDL="${B12X_MXFP8_TC_GEMV_PDL:-}"
B12X_WO_TC_GEMV_PDL="${B12X_WO_TC_GEMV_PDL:-}"
B12X_BF16_GEMV_PDL="${B12X_BF16_GEMV_PDL:-}"
B12X_DSA_INDEXER_PDL="${B12X_DSA_INDEXER_PDL:-}"
B12X_WARP_HIST_TOPK_PDL="${B12X_WARP_HIST_TOPK_PDL:-}"
B12X_PREFILL_128X256_PDL="${B12X_PREFILL_128X256_PDL:-}"
B12X_SITU_MOE_PDL="${B12X_SITU_MOE_PDL:-}"
B12X_SPEC_FUSE_PDL="${B12X_SPEC_FUSE_PDL:-}"
B12X_FUSED_FP8_PREFILL="${B12X_FUSED_FP8_PREFILL:-}"
B12X_DENSE_ATOM_24="${B12X_DENSE_ATOM_24:-}"
B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES="${B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES:-}"
B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES="${B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES:-}"
B12X_TURBO_ATTN="${B12X_TURBO_ATTN:-}"
B12X_COMPILE_WORKERS="${B12X_COMPILE_WORKERS:-}"
# Export iteration & graph-policy helpers (0/empty preserves baseline manifest hashes):
FLARE_REUSE_WEIGHTS="${FLARE_REUSE_WEIGHTS:-0}"
FLARE_COMPILE_WORKERS="${FLARE_COMPILE_WORKERS:-}"
FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION="${FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION:-0}"
# Export CPU affinity (auto = pass all online CPUs when kernel isolcpus is active so nvcc/CuTe-DSL compiles use all cores; off | <list>).
SPARK_EXPORT_CPU_AFFINITY="${SPARK_EXPORT_CPU_AFFINITY:-auto}"
# Lossless Nano export speedups (auto = enable when supported by installed hyperflare-recipes)
FLARE_LM_HEAD_QUANT="${FLARE_LM_HEAD_QUANT:-auto}"
FLARE_EXPERT_SCALE_COMPRESSION="${FLARE_EXPERT_SCALE_COMPRESSION:-auto}"
# Track whether user explicitly passed a non-empty DRAFT_HEAD_QUANT (default nvfp4 is auto-omitted when Nano drafts=0).
_DRAFT_HEAD_QUANT_EXPLICIT=0
if [[ -n "${DRAFT_HEAD_QUANT:-}" ]]; then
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
# Nano optional LocalSpark MTP overlay safetensors path (draft-only weights; preserves long-context acceptance with NANO_MTP_LOCAL_WINDOW).
NANO_MTP_OVERLAY="${NANO_MTP_OVERLAY:-}"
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
# Serve-time concurrency & draft overrides (no re-export; validated against core metadata before stopping live services).
FLARE_SERVE_MAX_CONCURRENCY="${FLARE_SERVE_MAX_CONCURRENCY:-}"
NANO_SERVE_MAX_CONCURRENCY="${NANO_SERVE_MAX_CONCURRENCY:-}"
GLIMMER_SERVE_MAX_CONCURRENCY="${GLIMMER_SERVE_MAX_CONCURRENCY:-}"
FLARE_SERVE_DRAFT_TOKENS="${FLARE_SERVE_DRAFT_TOKENS:-}"
NANO_SERVE_DRAFT_TOKENS="${NANO_SERVE_DRAFT_TOKENS:-}"
GLIMMER_SERVE_DRAFT_TOKENS="${GLIMMER_SERVE_DRAFT_TOKENS:-}"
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

_is_gb10_host() {
  local arch gpu="" nsmi_out=""
  arch="$(uname -m 2>/dev/null || true)"
  [[ "$arch" == "aarch64" || "$arch" == "arm64" ]] || return 1
  if command -v nvidia-smi >/dev/null 2>&1; then
    if nsmi_out="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
      gpu="$(printf '%s\n' "$nsmi_out" | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p;q}')"
    fi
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
      local norm_cpus=""
      norm_cpus="$(python3 - "$SPARK_CPU_AFFINITY" "${CPU_ONLINE_FILE:-/sys/devices/system/cpu/online}" <<'PY'
import os, re, sys, unicodedata

spec, online_path = sys.argv[1], sys.argv[2]

def parse_ranges(text, allow_controls=False):
    if not allow_controls and any(unicodedata.category(c) == "Cc" for c in text):
        return None
    ranges = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            return None
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not all(re.fullmatch(r"(0|[1-9][0-9]*)", x, re.ASCII) for x in pieces):
                return None
            a, b = int(pieces[0]), int(pieces[1])
            if a > b:
                return None
            ranges.append((a, b))
        else:
            if not re.fullmatch(r"(0|[1-9][0-9]*)", part, re.ASCII):
                return None
            v = int(part)
            ranges.append((v, v))
    return ranges if ranges else None

req_ranges = parse_ranges(spec, allow_controls=False)
if not req_ranges:
    sys.stderr.write(f"ERROR: Invalid SPARK_CPU_AFFINITY={spec!r} (expected auto, off, or ascending CPU list like '5-9,15-19').\n")
    sys.exit(1)

avail_ranges = None
if os.path.isfile(online_path):
    try:
        with open(online_path, "r", encoding="utf-8") as f:
            avail_ranges = parse_ranges(f.read(), allow_controls=True)
    except OSError:
        avail_ranges = None
if avail_ranges is None:
    cnt = os.cpu_count()
    if cnt and cnt > 0:
        avail_ranges = [(0, cnt - 1)]

max_allowed = max((b for _, b in avail_ranges), default=65535) if avail_ranges else 65535
for a, b in req_ranges:
    if b > max_allowed:
        sys.stderr.write(f"ERROR: SPARK_CPU_AFFINITY={spec!r} references offline/nonexistent CPU(s) above max online CPU {max_allowed}.\n")
        sys.exit(1)

avail = set()
if avail_ranges is not None:
    for a, b in avail_ranges:
        if b - a <= 65536:
            avail.update(range(a, b + 1))
    req = set()
    for a, b in req_ranges:
        req.update(range(a, b + 1))
    missing = sorted(req - avail)
    if missing:
        sys.stderr.write(f"ERROR: SPARK_CPU_AFFINITY={spec!r} references offline/nonexistent CPU(s): {missing}.\n")
        sys.exit(1)

print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in req_ranges))
PY
)" || return 1
      printf '%s' "$norm_cpus"
      ;;
  esac
}

# Resolve export CPU affinity for hyperflare-export.sh (systemd-run --user):
#   auto = when kernel isolcpus is active, return all online CPUs so nvcc/CuTe-DSL compiles use every core; otherwise empty.
#   off/none/"" = empty (no CPUAffinity override).
#   <list> = validated ascending CPU list (e.g. "0-19").
_resolve_export_cpu_affinity() {
  case "$SPARK_EXPORT_CPU_AFFINITY" in
    ""|off|none)
      return 0
      ;;
    auto)
      local iso_file="${CPU_ISOLATED_FILE:-/sys/devices/system/cpu/isolated}"
      local onl_file="${CPU_ONLINE_FILE:-/sys/devices/system/cpu/online}"
      if [[ -r "$iso_file" ]]; then
        local iso=""
        iso="$(tr -d '[:space:]' < "$iso_file" 2>/dev/null || true)"
        if [[ -n "$iso" && -r "$onl_file" ]]; then
          tr -d '[:space:]' < "$onl_file" 2>/dev/null || true
        fi
      fi
      return 0
      ;;
    *)
      local norm_cpus=""
      norm_cpus="$(python3 - "$SPARK_EXPORT_CPU_AFFINITY" "${CPU_ONLINE_FILE:-/sys/devices/system/cpu/online}" <<'PY'
import os, re, sys, unicodedata

spec, online_path = sys.argv[1], sys.argv[2]

def parse_ranges(text, allow_controls=False):
    if not allow_controls and any(unicodedata.category(c) == "Cc" for c in text):
        return None
    ranges = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            return None
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not all(re.fullmatch(r"(0|[1-9][0-9]*)", x, re.ASCII) for x in pieces):
                return None
            a, b = int(pieces[0]), int(pieces[1])
            if a > b:
                return None
            ranges.append((a, b))
        else:
            if not re.fullmatch(r"(0|[1-9][0-9]*)", part, re.ASCII):
                return None
            v = int(part)
            ranges.append((v, v))
    return ranges if ranges else None

req_ranges = parse_ranges(spec, allow_controls=False)
if not req_ranges:
    sys.stderr.write(f"ERROR: Invalid SPARK_EXPORT_CPU_AFFINITY={spec!r} (expected auto, off, or ascending CPU list like '0-19').\n")
    sys.exit(1)

avail_ranges = None
if os.path.isfile(online_path):
    try:
        with open(online_path, "r", encoding="utf-8") as f:
            avail_ranges = parse_ranges(f.read(), allow_controls=True)
    except OSError:
        avail_ranges = None
if avail_ranges is None:
    cnt = os.cpu_count()
    if cnt and cnt > 0:
        avail_ranges = [(0, cnt - 1)]

max_allowed = max((b for _, b in avail_ranges), default=65535) if avail_ranges else 65535
for a, b in req_ranges:
    if b > max_allowed:
        sys.stderr.write(f"ERROR: SPARK_EXPORT_CPU_AFFINITY={spec!r} references offline/nonexistent CPU(s) above max online CPU {max_allowed}.\n")
        sys.exit(1)

avail = set()
if avail_ranges is not None:
    for a, b in avail_ranges:
        if b - a <= 65536:
            avail.update(range(a, b + 1))
    req = set()
    for a, b in req_ranges:
        req.update(range(a, b + 1))
    missing = sorted(req - avail)
    if missing:
        sys.stderr.write(f"ERROR: SPARK_EXPORT_CPU_AFFINITY={spec!r} references offline/nonexistent CPU(s): {missing}.\n")
        sys.exit(1)

print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in req_ranges))
PY
)" || return 1
      printf '%s' "$norm_cpus"
      ;;
  esac
}

# Resolve flare binary to an absolute executable path:
# explicit FLARE_BIN > recorded $FLARE_ROOT/flare-bin.path > target/dist/flare > legacy target/release/flare.
_resolve_flare_bin() {
  if [[ -n "${FLARE_BIN:-}" ]]; then
    if [[ "$FLARE_BIN" == */* ]]; then
      _abs_path "$FLARE_BIN"
    else
      local resolved=""
      resolved="$(command -v "$FLARE_BIN" 2>/dev/null || true)"
      if [[ -n "$resolved" ]]; then
        _abs_path "$resolved"
      else
        printf '%s' "$FLARE_BIN"
      fi
    fi
    return 0
  fi
  if [[ -f "$FLARE_ROOT/flare-bin.path" ]]; then
    local recorded
    recorded="$(head -n 1 "$FLARE_ROOT/flare-bin.path" | tr -d '\r\n')"
    if [[ -n "$recorded" ]]; then
      recorded="$(_abs_path "$recorded")"
      if [[ -x "$recorded" ]]; then
        printf '%s' "$recorded"
        return 0
      fi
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

# Invoke curl without exposing API_KEY in process argv (passes Authorization header over stdin via -K -).
_curl_with_auth() {
  if [[ -n "${API_KEY:-}" ]]; then
    local hdr_cfg
    hdr_cfg="$(printf '%s' "$API_KEY" | python3 -c '
import sys
k = sys.stdin.read()
if "\n" in k or "\r" in k:
    sys.stderr.write("ERROR: API_KEY must not contain newline characters.\n")
    sys.exit(1)
k = k.replace("\\", "\\\\").replace("\"", "\\\"")
print(f"header = \"Authorization: Bearer {k}\"")
')" || return 1
    curl -K - "$@" <<< "$hdr_cfg"
  else
    curl "$@"
  fi
}

# Validate optional API_KEY before stopping services (passed via stdin to -c, never argv or heredoc).
# Rejects newlines, whitespace-only keys (which flare trims to empty = disabled auth), and leading/trailing whitespace.
_validate_api_key() {
  local key="${1:-}"
  [[ -n "$key" ]] || return 0
  printf '%s' "$key" | python3 -c '
import sys
key = sys.stdin.read()
if "\n" in key or "\r" in key:
    sys.stderr.write("ERROR: API_KEY must not contain newline characters.\n")
    sys.exit(1)
trimmed = key.strip()
if not trimmed:
    sys.stderr.write("ERROR: API_KEY must not be whitespace-only (HyperFlare trims key files and would silently disable authentication).\n")
    sys.exit(1)
if trimmed != key:
    sys.stderr.write("ERROR: API_KEY must not have leading or trailing whitespace (HyperFlare trims key files, changing the key).\n")
    sys.exit(1)
'
}

# Validate HOST as a literal IP address matching upstream flare-cli `host: IpAddr` (cli.rs:1294).
_validate_ip_host() {
  local host="${1:-}"
  python3 - "$host" <<'PY'
import ipaddress, sys
raw = sys.argv[1]
if not raw or not raw.isascii() or raw.strip() != raw or "%" in raw:
    sys.stderr.write(
        f"ERROR: Invalid HOST={raw!r} for HyperFlare (expected a literal IPv4 or IPv6 address like 0.0.0.0, 127.0.0.1, or ::1; hostnames like 'localhost' are rejected by flare run).\n"
    )
    sys.exit(1)
try:
    ipaddress.ip_address(raw)
except ValueError:
    sys.stderr.write(
        f"ERROR: Invalid HOST={raw!r} for HyperFlare (expected a literal IPv4 or IPv6 address like 0.0.0.0, 127.0.0.1, or ::1; hostnames like 'localhost' are rejected by flare run).\n"
    )
    sys.exit(1)
PY
}

# Validate served model alias matching upstream flare-cli `served_model_name()` (cli.rs:1907).
_validate_served_model_name() {
  local val="${1:-}" var_name="${2:-SERVED_MODEL_NAME}"
  python3 - "$val" "$var_name" <<'PY'
import sys, unicodedata
val, var_name = sys.argv[1], sys.argv[2]
if not val.strip() or any(unicodedata.category(c) == "Cc" for c in val):
    sys.stderr.write(
        f"ERROR: Invalid {var_name}={val!r} (served model name must not be empty, whitespace-only, or contain control characters).\n"
    )
    sys.exit(1)
PY
}

# Parse and validate ~/.config/flare/development-publisher.json strictly, selecting the profile matching
# the inspected core's signer fingerprint when present. Prints "<fp>\t<namespace>" (or empty if not needed).
_resolve_dev_publisher_fp() {
  local pub_json="$1" signer_fp="${2:-}" signer_ns="${3:-}"
  [[ -f "$pub_json" ]] || return 0
  python3 - "$pub_json" "$signer_fp" "$signer_ns" <<'PY'
import hashlib, json, sys

pub_path, signer_fp, signer_ns = sys.argv[1], sys.argv[2].strip().lower(), sys.argv[3].strip()
try:
    with open(pub_path, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception as exc:
    sys.stderr.write(f"ERROR: Failed to parse {pub_path}: {exc}\n")
    sys.exit(1)
if not isinstance(data, list):
    sys.stderr.write(f"ERROR: {pub_path} must contain a JSON array of publisher profiles.\n")
    sys.exit(1)

profiles = []
for idx, entry in enumerate(data):
    if not isinstance(entry, dict):
        continue
    ns = str(entry.get("namespace") or "").strip()
    is_dev = (ns == "local-development" or entry.get("development") is True)
    if not is_dev:
        continue
    pk = entry.get("public_key")
    raw = None
    if isinstance(pk, str):
        s = pk.strip()
        if len(s) == 64:
            try:
                raw = bytes.fromhex(s)
            except ValueError:
                raw = None
    elif isinstance(pk, list) and len(pk) == 32 and all(type(b) is int and 0 <= b <= 255 for b in pk):
        raw = bytes(pk)
    if raw is None or len(raw) != 32:
        sys.stderr.write(
            f"ERROR: Invalid development publisher public_key at index {idx} in {pub_path} "
            "(expected 64-char hex string or 32-element byte array).\n"
        )
        sys.exit(1)
    if raw == b"\x00" * 32:
        sys.stderr.write(
            f"ERROR: Invalid all-zero development publisher public_key at index {idx} in {pub_path}.\n"
        )
        sys.exit(1)
    fp = hashlib.sha256(raw).hexdigest()
    profiles.append((fp, ns or "local-development"))

if not profiles:
    sys.stderr.write(f"ERROR: No local-development publisher profile found in {pub_path}.\n")
    sys.exit(1)

if signer_fp:
    for fp, ns in profiles:
        if fp == signer_fp:
            print(f"{fp}\t{ns}")
            sys.exit(0)
    if signer_ns == "local-development":
        sys.stderr.write(
            f"ERROR: Core is signed by local-development fingerprint '{signer_fp}', which does not match any profile in {pub_path}.\n"
        )
        sys.exit(1)
    # Signed by a non-development publisher; no development approval flags needed.
    sys.exit(0)

# No signer metadata in inspect output: use the first validated development profile.
fp, ns = profiles[0]
print(f"{fp}\t{ns}")
PY
}

# Normalize allowlisted b12x boolean env vars (matching FlashInfer b12x truthy/falsy parsing).
_norm_b12x_bool() {
  local raw="${1:-}" name="${2:-B12X_VAR}"
  if [[ -z "$raw" ]]; then
    return 0
  fi
  local lower
  lower="$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    1|true|yes|on)   printf '1' ;;
    0|false|no|off)  printf '0' ;;
    *)
      echo "ERROR: Invalid ${name}='${raw}' (expected empty, 1/true/yes/on, or 0/false/no/off)." >&2
      return 1
      ;;
  esac
}

# Validate FLARE_PREFIX_CACHE_MEMORY using exact upstream selene/src/offload.rs parse_size semantics.
# Sets FLARE_PREFIX_CACHE_MEMORY_BYTES (0 when empty or 0).
FLARE_PREFIX_CACHE_MEMORY_BYTES=0
_validate_prefix_cache_memory() {
  local val="${1:-}"
  FLARE_PREFIX_CACHE_MEMORY_BYTES=0
  [[ -n "$val" ]] || return 0
  FLARE_PREFIX_CACHE_MEMORY_BYTES="$(_parse_flare_size_bytes "$val" "FLARE_PREFIX_CACHE_MEMORY")" || return 1
  return 0
}

# Validate optional NVMe disk prefix cache directory (must be non-empty, no newlines/control chars).
# Populates FLARE_PREFIX_CACHE_DISK_ABS (canonical absolute path) when set.
FLARE_PREFIX_CACHE_DISK_ABS=""
_validate_prefix_cache_disk() {
  local val="${1:-}"
  FLARE_PREFIX_CACHE_DISK_ABS=""
  [[ -n "$val" ]] || return 0
  python3 - "$val" <<'PY' || return 1
import sys, unicodedata
raw = sys.argv[1]
if not raw or raw.strip() != raw or "\n" in raw or "\r" in raw or any(unicodedata.category(c) == "Cc" for c in raw):
    sys.stderr.write(f"ERROR: Invalid FLARE_PREFIX_CACHE_DISK={raw!r} (expected non-empty directory path without leading/trailing whitespace or control characters).\n")
    sys.exit(1)
PY
  # Fail closed on dangling/non-directory symlinks or non-directory ancestors BEFORE realpath -m resolves past them.
  local _chk_path="$val"
  if [[ "$_chk_path" == "~" ]]; then
    _chk_path="$HOME"
  elif [[ "$_chk_path" == "~/"* ]]; then
    _chk_path="$HOME/${_chk_path#\~/}"
  fi
  if [[ "$_chk_path" != /* ]]; then
    _chk_path="$PWD/$_chk_path"
  fi
  local _walk="$_chk_path"
  while [[ "$_walk" != "/" && "$_walk" == */ ]]; do
    _walk="${_walk%/}"
  done
  while [[ -n "$_walk" && "$_walk" != "/" ]]; do
    if [[ -L "$_walk" && ! -d "$_walk" ]]; then
      echo "ERROR: FLARE_PREFIX_CACHE_DISK='${val}' contains dangling or non-directory symlink '${_walk}' (refusing to create directory at broken symlink target)." >&2
      return 1
    elif [[ -e "$_walk" && ! -d "$_walk" ]]; then
      echo "ERROR: FLARE_PREFIX_CACHE_DISK='${val}' contains non-directory component '${_walk}'." >&2
      return 1
    fi
    local _parent
    _parent="$(dirname "$_walk")"
    [[ "$_parent" == "$_walk" ]] && break
    _walk="$_parent"
  done
  FLARE_PREFIX_CACHE_DISK_ABS="$(_abs_path "$val")"
  if [[ -e "$FLARE_PREFIX_CACHE_DISK_ABS" && ! -d "$FLARE_PREFIX_CACHE_DISK_ABS" ]]; then
    echo "ERROR: FLARE_PREFIX_CACHE_DISK='${FLARE_PREFIX_CACHE_DISK_ABS}' exists and is not a directory." >&2
    return 1
  fi
  # Warn if target filesystem is tmpfs (HyperFlare disk store uses O_DIRECT + io_uring, which requires a real filesystem like NVMe).
  if command -v stat >/dev/null 2>&1; then
    local probe="$FLARE_PREFIX_CACHE_DISK_ABS"
    while [[ -n "$probe" && "$probe" != "/" && ! -e "$probe" ]]; do
      probe="$(dirname "$probe")"
    done
    local fstype=""
    fstype="$(stat -f -c '%T' "$probe" 2>/dev/null || true)"
    if [[ "$fstype" == "tmpfs" || "$fstype" == "ramfs" ]]; then
      echo "[WARN] FLARE_PREFIX_CACHE_DISK='${FLARE_PREFIX_CACHE_DISK_ABS}' resolves to ${fstype}; HyperFlare's O_DIRECT disk tier requires a real filesystem (e.g. NVMe ext4/xfs), not RAM-backed ${fstype}." >&2
    fi
  fi
  return 0
}

# Validate optional FLARE_PREFIX_CACHE_DISK_LIMIT using exact upstream parse_size semantics.
# Sets FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES (empty when unset, else integer bytes).
FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES=""
_validate_prefix_cache_disk_limit() {
  local val="${1:-}"
  FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES=""
  [[ -n "$val" ]] || return 0
  FLARE_PREFIX_CACHE_DISK_LIMIT_BYTES="$(_parse_flare_size_bytes "$val" "FLARE_PREFIX_CACHE_DISK_LIMIT")" || return 1
  return 0
}

# Exact port of upstream selene/src/offload.rs parse_drain_on_shutdown (on, off, 0, or positive finite duration < 2^63 s).
# Sets FLARE_PREFIX_DRAIN_SECONDS: "" (unset), "0" (off/0), "-1" (on/unbounded), or positive ceil integer seconds.
FLARE_PREFIX_DRAIN_SECONDS=""
_validate_drain_on_shutdown() {
  local val="${1:-}"
  FLARE_PREFIX_DRAIN_SECONDS=""
  [[ -n "$val" ]] || return 0
  FLARE_PREFIX_DRAIN_SECONDS="$(python3 - "$val" <<'PY'
import math, re, sys, unicodedata
raw = sys.argv[1]
err = f"ERROR: Invalid FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN={raw!r} (expected on, off, 0, or a positive duration such as 30s, 90s, 2m, 500ms).\n"
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(err)
    sys.exit(1)
text = raw.strip(" \t")
if text == "on":
    print("-1")
    sys.exit(0)
if text in ("off", "0"):
    print("0")
    sys.exit(0)
scale = 1.0
num = text
for suf, mult in (("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)):
    if text.endswith(suf):
        num = text[:-len(suf)]
        scale = mult
        break
if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", num, re.ASCII):
    sys.stderr.write(err)
    sys.exit(1)
try:
    secs = float(num) * scale
except ValueError:
    sys.stderr.write(err)
    sys.exit(1)
if not (math.isfinite(secs) and secs >= 5e-10 and secs < float(1 << 63)):
    sys.stderr.write(err)
    sys.exit(1)
print(max(1, int(math.ceil(secs))))
PY
)" || return 1
  return 0
}

# Exact port of upstream selene/src/offload.rs parse_max_age (off or positive finite duration < 2^63 s).
_validate_max_age() {
  local val="${1:-}"
  [[ -n "$val" ]] || return 0
  python3 - "$val" <<'PY'
import math, re, sys, unicodedata
raw = sys.argv[1]
err = f"ERROR: Invalid FLARE_PREFIX_CACHE_MAX_AGE={raw!r} (expected off or a positive duration such as 2h, 30m, 3600s).\n"
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(err)
    sys.exit(1)
text = raw.strip(" \t")
if text == "off":
    sys.exit(0)
if text in ("on", "0"):
    sys.stderr.write(err)
    sys.exit(1)
scale = 1.0
num = text
for suf, mult in (("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)):
    if text.endswith(suf):
        num = text[:-len(suf)]
        scale = mult
        break
if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", num, re.ASCII):
    sys.stderr.write(err)
    sys.exit(1)
try:
    secs = float(num) * scale
except ValueError:
    sys.stderr.write(err)
    sys.exit(1)
if not (math.isfinite(secs) and secs >= 5e-10 and secs < float(1 << 63)):
    sys.stderr.write(err)
    sys.exit(1)
PY
}

# Exact port of upstream helios/src/runtime_core/limits.rs KvCacheLimit::from_str.
_validate_kv_cache_limit() {
  local val="${1:-}"
  [[ -n "$val" ]] || return 0
  python3 - "$val" <<'PY'
import sys, unicodedata
raw = sys.argv[1]
err = f"ERROR: Invalid FLARE_KV_CACHE_LIMIT={raw!r} (expected auto, memory, context, concurrency, or a positive 64-bit token count like 262144).\n"
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(err)
    sys.exit(1)
t = raw.strip(" \t")
if not t or not t.isascii():
    sys.stderr.write(err)
    sys.exit(1)
if t.lower() in ("auto", "memory", "context", "concurrency"):
    sys.exit(0)
if t.isdigit():
    n = int(t)
    if 1 <= n <= (1 << 64) - 1:
        sys.exit(0)
sys.stderr.write(err)
sys.exit(1)
PY
}

# Exact port of upstream helios/src/execution/sleep.rs parse_sleep_on_idle (off or whole-second duration >= 1s < 2^63).
# Sets FLARE_SLEEP_ON_IDLE_ACTIVE (0 or 1).
FLARE_SLEEP_ON_IDLE_ACTIVE=0
_validate_sleep_on_idle() {
  local val="${1:-}"
  FLARE_SLEEP_ON_IDLE_ACTIVE=0
  [[ -n "$val" ]] || return 0
  FLARE_SLEEP_ON_IDLE_ACTIVE="$(python3 - "$val" <<'PY'
import math, re, sys, unicodedata
raw = sys.argv[1]
err = f"ERROR: Invalid FLARE_SLEEP_ON_IDLE={raw!r} (expected off or a positive whole-second duration >= 1s such as 5m, 300s, 1h).\n"
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(err)
    sys.exit(1)
text = raw.strip(" \t")
err = f"ERROR: Invalid FLARE_SLEEP_ON_IDLE={raw!r} (expected off or a positive whole-second duration >= 1s such as 5m, 300s, 1h).\n"
if text == "off":
    print("0")
    sys.exit(0)
scale = 1.0
num = text
for suf, mult in (("s", 1.0), ("m", 60.0), ("h", 3600.0)):
    if text.endswith(suf):
        num = text[:-len(suf)]
        scale = mult
        break
if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", num, re.ASCII):
    sys.stderr.write(err)
    sys.exit(1)
try:
    secs = float(num) * scale
except ValueError:
    sys.stderr.write(err)
    sys.exit(1)
if not (math.isfinite(secs) and secs >= 1.0 and secs < float(1 << 63) and secs == math.trunc(secs)):
    sys.stderr.write(err)
    sys.exit(1)
print("1")
PY
)" || return 1
  return 0
}

# Validate FLARE_WAKE_ON_REQUEST (empty | 1/on/true | 0/off/false) -> prints normalized "", "1", or "0".
_validate_wake_on_request() {
  local val="${1:-}"
  [[ -n "$val" ]] || return 0
  _norm_b12x_bool "$val" "FLARE_WAKE_ON_REQUEST"
}

# Warn on GB10 UMA when uncompressed RAM prefix cache is enabled (memory.rs:901-945,4215-4265 subtracts it from on-GPU KV).
_warn_if_gb10_uncompressed_prefix_ram() {
  if [[ "$FLARE_PREFIX_CACHE_MEMORY_BYTES" != "0" && "$FLARE_LOSSLESS_KV_COMPRESSION" == "off" ]] && _is_gb10_host; then
    echo "[WARN] On GB10 unified memory, FLARE_PREFIX_CACHE_MEMORY=${FLARE_PREFIX_CACHE_MEMORY} with FLARE_LOSSLESS_KV_COMPRESSION=off subtracts from on-GPU KV capacity to store an uncompressed copy in the same DRAM (helios/src/runtime_core/memory.rs:4215)." >&2
    echo "       For net-positive prefix caching on GB10, pair with FLARE_LOSSLESS_KV_COMPRESSION=cpu (2-3x lossless ZKV1 on CPU, 0 GPU SMs) or use FLARE_PREFIX_CACHE_DISK=<nvme-dir>." >&2
  fi
}

# Exact port of upstream selene/src/offload.rs parse_size (ASCII digits only, checked u64::MAX + sub-byte rejection).
# Prints parsed byte count on stdout; exits non-zero on invalid syntax, sub-byte nonzero, or u64 overflow.
_parse_flare_size_bytes() {
  local val="$1" var_name="${2:-size}"
  python3 - "$val" "$var_name" <<'PY'
import sys, unicodedata

raw, var_name = sys.argv[1], sys.argv[2]
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(f"ERROR: Invalid {var_name}={raw!r} (must not contain control characters).\n")
    sys.exit(1)
text = raw.strip(" \t")
end = 0
while end < len(text) and (text[end] in "0123456789."):
    end += 1
num, suffix = text[:end], text[end:].strip()
if not num or num.count(".") > 1 or num == ".":
    sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (expected ASCII size like 8G, 1.5G, 8GiB, 512M, or 0).\n")
    sys.exit(1)
int_part, frac_part = (num.split(".", 1) if "." in num else (num, ""))
if suffix:
    if not suffix.isascii():
        sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (unsupported non-ASCII suffix '{suffix}').\n")
        sys.exit(1)
    unit = suffix[0].upper()
    tail = suffix[1:]
    if tail.lower() not in ("", "b", "ib"):
        sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (unsupported suffix '{suffix}'; use K/M/G/T with optional B or iB).\n")
        sys.exit(1)
    if unit == "B":
        if tail != "":
            sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (unsupported suffix '{suffix}').\n")
            sys.exit(1)
        shift = 0
    elif unit in ("K", "M", "G", "T"):
        shift = {"K": 10, "M": 20, "G": 30, "T": 40}[unit]
    else:
        sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (unsupported unit '{unit}').\n")
        sys.exit(1)
else:
    shift = 0
if shift == 0 and "." in num:
    sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (fractional sizes require K/M/G/T unit).\n")
    sys.exit(1)

U64_MAX = (1 << 64) - 1
int_val = int(int_part) if int_part else 0
if int_val > (U64_MAX >> shift):
    sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (size overflows u64).\n")
    sys.exit(1)
int_bytes = int_val << shift
scale = 1 << shift
carry = 0
for ch in reversed(frac_part):
    v = (ord(ch) - 48) * scale + carry
    carry = v // 10
total = int_bytes + carry
if total > U64_MAX:
    sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (size overflows u64).\n")
    sys.exit(1)
if total == 0 and any(ch in "123456789" for ch in num):
    sys.stderr.write(f"ERROR: Invalid {var_name}='{raw}' (nonzero sub-byte size rounds to 0 bytes and is rejected upstream).\n")
    sys.exit(1)
print(total)
PY
}

# Exact port of upstream helios/src/runtime_core/limits.rs NumericMemoryLimit / MemoryLimit (allow_zero=False).
_validate_memory_limit() {
  local val="${1:-}"
  [[ -n "$val" ]] || return 0
  python3 - "$val" <<'PY'
import math, sys, unicodedata

raw = sys.argv[1]
msg = (
    f"ERROR: Invalid FLARE_MEMORY_LIMIT='{raw}' "
    "(expected empty, greedy, a positive size with unit like 110G/30GiB, a reserve like -10G, or a fraction in (0, 1] like 0.8).\n"
)
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw):
    sys.stderr.write(msg)
    sys.exit(1)
text = raw.strip(" \t")
if not text:
    sys.stderr.write(msg)
    sys.exit(1)
if text.isascii() and text.lower() == "greedy":
    sys.exit(0)
reserve = text.startswith("-")
number = text[1:] if reserve else text
if not number or not number.isascii():
    sys.stderr.write(msg)
    sys.exit(1)

if any(c.isalpha() for c in number):
    if number[0].isspace():
        sys.stderr.write(msg)
        sys.exit(1)
    end = 0
    while end < len(number) and number[end] in "0123456789.":
        end += 1
    num, suffix = number[:end], number[end:].strip()
    if not num or num.count(".") > 1 or num == "." or not suffix:
        sys.stderr.write(msg)
        sys.exit(1)
    int_part, frac_part = (num.split(".", 1) if "." in num else (num, ""))
    unit = suffix[0].upper()
    tail = suffix[1:]
    if tail.lower() not in ("", "b", "ib"):
        sys.stderr.write(msg)
        sys.exit(1)
    if unit == "B":
        if tail != "":
            sys.stderr.write(msg)
            sys.exit(1)
        shift = 0
    elif unit in ("K", "M", "G", "T"):
        shift = {"K": 10, "M": 20, "G": 30, "T": 40}[unit]
    else:
        sys.stderr.write(msg)
        sys.exit(1)
    if shift == 0 and "." in num:
        sys.stderr.write(msg)
        sys.exit(1)
    U64_MAX = (1 << 64) - 1
    int_val = int(int_part) if int_part else 0
    if int_val > (U64_MAX >> shift):
        sys.stderr.write(msg)
        sys.exit(1)
    scale = 1 << shift
    carry = 0
    for ch in reversed(frac_part):
        v = (ord(ch) - 48) * scale + carry
        carry = v // 10
    total = (int_val << shift) + carry
    if total > U64_MAX or (total == 0 and any(ch in "123456789" for ch in num)):
        sys.stderr.write(msg)
        sys.exit(1)
    if total == 0 and not reserve:
        sys.stderr.write(msg)
        sys.exit(1)
else:
    if reserve or not all(ch in "0123456789." for ch in number) or number.count(".") > 1 or number == ".":
        sys.stderr.write(msg)
        sys.exit(1)
    try:
        frac = float(number)
    except ValueError:
        sys.stderr.write(msg)
        sys.exit(1)
    if not math.isfinite(frac) or not (0.0 < frac <= 1.0):
        sys.stderr.write(msg)
        sys.exit(1)
PY
}

# Validate FLARE_KV_CACHE_EXTEND against upstream helios/src/runtime_core/limits.rs (ASCII + checked u64::MAX) & memory.rs.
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
      python3 - "$val" <<'PY'
import re, sys, unicodedata
if any(unicodedata.category(c) == "Cc" and c != "\t" for c in sys.argv[1]):
    sys.stderr.write(f"ERROR: Invalid FLARE_KV_CACHE_EXTEND={sys.argv[1]!r} (must not contain control characters).\n")
    sys.exit(1)
raw = sys.argv[1].strip(" \t")
m = re.fullmatch(r'([1-9][0-9]*)([kKmM]?)', raw, re.ASCII)
if not m:
    sys.stderr.write(
        f"ERROR: Invalid FLARE_KV_CACHE_EXTEND='{sys.argv[1]}' "
        "(expected off, auto, ram [discrete GPU only], or positive ASCII token count like 512k/2M; 0 and G suffixes are rejected upstream).\n"
    )
    sys.exit(1)
digits, suffix = m.group(1), m.group(2).lower()
mult = {"": 1, "k": 1_000, "m": 1_000_000}[suffix]
U64_MAX = (1 << 64) - 1
if int(digits) * mult > U64_MAX:
    sys.stderr.write(f"ERROR: Invalid FLARE_KV_CACHE_EXTEND='{sys.argv[1]}' (token count overflows u64).\n")
    sys.exit(1)
PY
      ;;
  esac
}

# Parse and validate EXTRA_FLARE_ARGS with checked exit status.
# Rejects malformed quoting, conflicting managed flags, retired flags, missing option values, invalid offload-tier
# sizes/pool addresses/auth, invalid --core-parameter syntax, and invalid disaggregated prefill combinations
# (matching upstream selene/src/pool/options.rs, flare/src/configuration.rs, cli.rs).
# Populates global EXTRA_ARGS_ARR, EXTRA_HAS_POSITIVE_OFFLOAD (0|1), EXTRA_CORE_PARAMS_JSON.
EXTRA_CORE_PARAMS_JSON="{}"
_parse_and_validate_extra_flare_args() {
  local raw="${1:-}" kv_codec="${2:-}"
  EXTRA_ARGS_ARR=()
  EXTRA_HAS_POSITIVE_OFFLOAD=0
  EXTRA_CORE_PARAMS_JSON="{}"
  [[ -n "$raw" ]] || return 0

  local parsed_json
  parsed_json="$(FLARE_PREFIX_CACHE_DISK="${FLARE_PREFIX_CACHE_DISK:-}" FLARE_PREFIX_CACHE_DISK_LIMIT="${FLARE_PREFIX_CACHE_DISK_LIMIT:-}" python3 - "$raw" "$kv_codec" <<'PY'
import codecs, ipaddress, json, math, os, re, shlex, sys, unicodedata, urllib.parse
try:
    import idna as _idna
except ImportError:
    _idna = None

raw, kv_codec = sys.argv[1], sys.argv[2].strip().lower()
env_prefix_disk = bool(os.environ.get("FLARE_PREFIX_CACHE_DISK", "").strip())
env_prefix_disk_limit = bool(os.environ.get("FLARE_PREFIX_CACHE_DISK_LIMIT", "").strip())
try:
    parts = shlex.split(raw)
except ValueError as exc:
    sys.stderr.write(f"ERROR: Invalid EXTRA_FLARE_ARGS quoting: {exc}\n")
    sys.exit(1)

managed_with_val = {
    "--max-concurrency": "FLARE_SERVE_MAX_CONCURRENCY / NANO_SERVE_MAX_CONCURRENCY / GLIMMER_SERVE_MAX_CONCURRENCY",
    "--mtp-draft-tokens": "FLARE_SERVE_DRAFT_TOKENS / NANO_SERVE_DRAFT_TOKENS / GLIMMER_SERVE_DRAFT_TOKENS",
    "--lossless-kv-compression": "FLARE_LOSSLESS_KV_COMPRESSION",
    "--kv-cache-extend": "FLARE_KV_CACHE_EXTEND",
    "--kv-cache-limit": "FLARE_KV_CACHE_LIMIT",
    "--prefix-cache-memory": "FLARE_PREFIX_CACHE_MEMORY",
    "--prefix-cache-drain-on-shutdown": "FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN",
    "--prefix-cache-max-age": "FLARE_PREFIX_CACHE_MAX_AGE",
    "--sleep-on-idle": "FLARE_SLEEP_ON_IDLE",
    "--sleep-on-idle-level": "FLARE_SLEEP_ON_IDLE (level 2 auto-selected on GB10 UMA)",
    "--memory-limit": "FLARE_MEMORY_LIMIT",
    "--scheduler-policy": "FLARE_SCHEDULER_POLICY",
    "--served-model-name": "SERVED_MODEL_NAME / NANO_SERVED_NAME / GLIMMER_SERVED_NAME",
    "--host": "HOST",
    "--port": "PORT",
    "--gpus": "wrapper GPU selection",
    "--api-key": "API_KEY",
    "--api-key-file": "API_KEY",
    "--dangerously-approve-key": "wrapper local-development publisher approval",
    "--dangerously-accept-publisher": "wrapper local-development publisher approval",
}
if env_prefix_disk or env_prefix_disk_limit:
    managed_with_val["--prefix-cache-disk"] = "FLARE_PREFIX_CACHE_DISK"
    managed_with_val["--prefix-cache-disk-limit"] = "FLARE_PREFIX_CACHE_DISK_LIMIT"
managed_bool = {
    "--mtp-adaptive-verification": "FLARE_MTP_ADAPTIVE_VERIFICATION",
    "--no-mtp-adaptive-verification": "FLARE_MTP_ADAPTIVE_VERIFICATION",
    "--wake-on-request": "FLARE_WAKE_ON_REQUEST",
    "--no-wake-on-request": "FLARE_WAKE_ON_REQUEST",
    "--no-advertise": "FLARE_ADVERTISE=0",
    "--offline": "wrapper --offline default",
}

def parse_size(raw_size, flag_name):
    if any(unicodedata.category(c) == "Cc" and c != "\t" for c in raw_size):
        sys.stderr.write(f"ERROR: Invalid {flag_name} size {raw_size!r} in EXTRA_FLARE_ARGS.\n")
        sys.exit(1)
    text = raw_size.strip(" \t")
    end = 0
    while end < len(text) and text[end] in "0123456789.":
        end += 1
    num, suffix = text[:end], text[end:].strip()
    if not num or num.count(".") > 1 or num == ".":
        sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
        sys.exit(1)
    int_part, frac_part = (num.split(".", 1) if "." in num else (num, ""))
    if suffix:
        if not suffix.isascii():
            sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
            sys.exit(1)
        unit = suffix[0].upper()
        tail = suffix[1:]
        if tail.lower() not in ("", "b", "ib"):
            sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
            sys.exit(1)
        if unit == "B":
            if tail != "":
                sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
                sys.exit(1)
            shift = 0
        elif unit in ("K", "M", "G", "T"):
            shift = {"K": 10, "M": 20, "G": 30, "T": 40}[unit]
        else:
            sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
            sys.exit(1)
    else:
        shift = 0
    if shift == 0 and "." in num:
        sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
        sys.exit(1)
    U64_MAX = (1 << 64) - 1
    int_val = int(int_part) if int_part else 0
    if int_val > (U64_MAX >> shift):
        sys.stderr.write(f"ERROR: {flag_name} size '{raw_size}' overflows u64 in EXTRA_FLARE_ARGS.\n")
        sys.exit(1)
    total = (int_val << shift)
    scale = 1 << shift
    carry = 0
    for ch in reversed(frac_part):
        v = (ord(ch) - 48) * scale + carry
        carry = v // 10
    total += carry
    if total > U64_MAX or (total == 0 and any(ch in "123456789" for ch in num)):
        sys.stderr.write(f"ERROR: Invalid {flag_name} size '{raw_size}' in EXTRA_FLARE_ARGS.\n")
        sys.exit(1)
    return total

# Exact port of upstream selene/src/pool/options.rs pool_address() (matches Rust Ipv6Addr & char::is_control).
# Returns "unix", "tcp_tls", or "tcp_plain".
def validate_pool_address(text):
    err = f"ERROR: Invalid --prefix-cache-pool address '{text}' in EXTRA_FLARE_ARGS (use unix:PATH, HOST:PORT, or tls:HOST:PORT with nonzero port).\n"
    if text.startswith("unix:"):
        path = text[5:]
        if not path or any(unicodedata.category(c) == "Cc" for c in path):
            sys.stderr.write(err)
            sys.exit(1)
        return "unix"
    is_tls = text.startswith("tls:")
    addr = text[4:] if is_tls else text
    if ":" not in addr:
        sys.stderr.write(err)
        sys.exit(1)
    host, port = addr.rsplit(":", 1)
    if host.startswith("[") and host.endswith("]"):
        ip_str = host[1:-1]
        if "%" in ip_str or not ip_str.isascii():
            host_ok = False
        else:
            try:
                ipaddress.IPv6Address(ip_str)
                host_ok = True
            except ValueError:
                host_ok = False
    else:
        if not host or not host.isascii():
            host_ok = False
        else:
            trimmed = host[:-1] if host.endswith(".") else host
            labels = trimmed.split(".")
            host_ok = bool(trimmed) and all(
                bool(lbl) and not lbl.startswith("-") and not lbl.endswith("-")
                and all(c.isalnum() or c == "-" for c in lbl)
                for lbl in labels
            )
    port_ok = bool(port) and all(c in "0123456789" for c in port) and 1 <= int(port) <= 65535
    if not (host_ok and port_ok):
        sys.stderr.write(err)
        sys.exit(1)
    return "tcp_tls" if is_tls else "tcp_plain"

# Exact port of upstream flare/src/configuration.rs validate_prefill_server_url() (matching Rust url 2.5.8 / WHATWG URL host rules).
def validate_prefill_server_url(raw_url):
    err = (
        f"ERROR: Invalid --prefill-server URL '{raw_url}' in EXTRA_FLARE_ARGS "
        "(must be a valid http:// or https:// URL with a valid host).\n"
    )
    trimmed = raw_url.strip()
    if not trimmed or any(c.isspace() or unicodedata.category(c) == "Cc" for c in trimmed):
        sys.stderr.write(err)
        sys.exit(1)
    try:
        parsed = urllib.parse.urlsplit(trimmed)
        _ = parsed.port
    except ValueError:
        sys.stderr.write(err)
        sys.exit(1)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        sys.stderr.write(err)
        sys.exit(1)
    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if not hostport:
        sys.stderr.write(err)
        sys.exit(1)
    if hostport.startswith("["):
        if "]" not in hostport:
            sys.stderr.write(err)
            sys.exit(1)
        end_br = hostport.index("]")
        ip6 = hostport[1:end_br]
        rest = hostport[end_br + 1:]
        if rest:
            if not rest.startswith(":"):
                sys.stderr.write(err)
                sys.exit(1)
            port_s = rest[1:]
            if port_s and not (port_s.isascii() and port_s.isdigit() and int(port_s) <= 65535):
                sys.stderr.write(err)
                sys.exit(1)
        if "%" in ip6 or not ip6.isascii():
            sys.stderr.write(err)
            sys.exit(1)
        try:
            ipaddress.IPv6Address(ip6)
        except ValueError:
            sys.stderr.write(err)
            sys.exit(1)
        return
    if ":" in hostport:
        raw_host, port_s = hostport.rsplit(":", 1)
        if ":" in raw_host:
            sys.stderr.write(err)
            sys.exit(1)
        if port_s and not (port_s.isascii() and port_s.isdigit() and int(port_s) <= 65535):
            sys.stderr.write(err)
            sys.exit(1)
    else:
        raw_host = hostport
    if not raw_host:
        sys.stderr.write(err)
        sys.exit(1)
    # Percent-decode UTF-8 (WHATWG special-scheme host parser); invalid %XX leaves literal '%' which is forbidden.
    out_bytes = bytearray()
    k = 0
    rb = raw_host.encode("utf-8")
    hex_bytes = set(b"0123456789abcdefABCDEF")
    while k < len(rb):
        if rb[k] == 0x25 and k + 2 < len(rb) and rb[k + 1] in hex_bytes and rb[k + 2] in hex_bytes:
            out_bytes.append(int(rb[k + 1:k + 3], 16))
            k += 3
        else:
            out_bytes.append(rb[k])
            k += 1
    try:
        domain = out_bytes.decode("utf-8")
    except UnicodeDecodeError:
        sys.stderr.write(err)
        sys.exit(1)
    forbidden_domain = set(" #%/:<>?@[\\]^|\x7f")
    if not domain or any(ord(c) <= 0x1F or c in forbidden_domain or unicodedata.category(c) == "Cc" for c in domain):
        sys.stderr.write(err)
        sys.exit(1)
    # WHATWG / UTS #46 domain_to_ascii(be_strict=false) matching Rust url 2.5.8 (idna crate:
    # CheckBidi=true, CheckJoiners=true, UseSTD3ASCIIRules=false, Transitional_Processing=false, Hyphens=Allow).
    def check_contextj(ulbl):
        for idx, ch in enumerate(ulbl):
            if ch in ("\u200c", "\u200d"):
                if _idna is not None:
                    if not _idna.core.valid_contextj(ulbl, idx):
                        return False
                else:
                    if idx == 0 or unicodedata.combining(ulbl[idx - 1]) != 9:
                        return False
        return True

    def check_bidi_domain(unicode_labels):
        # Domain-wide RFC 5893 Section 2 CheckBidi across ALL labels when ANY label contains R/AL/AN.
        if not any(
            unicodedata.bidirectional(ch) in ("R", "AL", "AN")
            for ulbl in unicode_labels for ch in ulbl
        ):
            return True
        rtl_allowed = {"R", "AL", "AN", "EN", "ES", "CS", "ET", "ON", "BN", "NSM"}
        ltr_allowed = {"L", "EN", "ES", "CS", "ET", "ON", "BN", "NSM"}
        for ulbl in unicode_labels:
            if not ulbl:
                continue
            bc = [unicodedata.bidirectional(ch) for ch in ulbl]
            if bc[0] in ("R", "AL"):
                if any(b not in rtl_allowed for b in bc):
                    return False
                end = len(bc) - 1
                while end >= 0 and bc[end] == "NSM":
                    end -= 1
                if end < 0 or bc[end] not in ("R", "AL", "EN", "AN"):
                    return False
                if "EN" in bc and "AN" in bc:
                    return False
            elif bc[0] == "L":
                if any(b not in ltr_allowed for b in bc):
                    return False
                end = len(bc) - 1
                while end >= 0 and bc[end] == "NSM":
                    end -= 1
                if end < 0 or bc[end] not in ("L", "EN"):
                    return False
            else:
                return False
        return True

    try:
        if _idna is not None:
            mapped = _idna.uts46_remap(domain, std3_rules=False, transitional=False)
        else:
            mapped = unicodedata.normalize(
                "NFC",
                domain.translate({0x3002: ".", 0xFF0E: ".", 0xFF61: "."}).lower(),
            )
    except Exception:
        sys.stderr.write(err)
        sys.exit(1)
    if not mapped or any(ord(c) <= 0x1F or c in forbidden_domain or unicodedata.category(c) == "Cc" for c in mapped):
        sys.stderr.write(err)
        sys.exit(1)
    unicode_labels = []
    for lbl in mapped.split("."):
        if not lbl:
            unicode_labels.append("")
            continue
        if lbl.isascii():
            low = lbl.lower()
            if low.startswith("xn--"):
                payload = low[4:]
                if not payload:
                    sys.stderr.write(err)
                    sys.exit(1)
                try:
                    decoded = codecs.decode(payload.encode("ascii"), "punycode")
                    reencoded = codecs.encode(decoded, "punycode").decode("ascii").lower()
                except Exception:
                    sys.stderr.write(err)
                    sys.exit(1)
                if (
                    not decoded
                    or decoded.isascii()
                    or reencoded != payload
                    or unicodedata.normalize("NFC", decoded) != decoded
                    or "." in decoded
                    or any(ord(c) <= 0x1F or c in forbidden_domain or unicodedata.category(c) == "Cc" for c in decoded)
                    or unicodedata.category(decoded[0]).startswith("M")
                    or not check_contextj(decoded)
                ):
                    sys.stderr.write(err)
                    sys.exit(1)
                if _idna is not None:
                    try:
                        if _idna.uts46_remap(decoded, std3_rules=False, transitional=False) != decoded:
                            sys.stderr.write(err)
                            sys.exit(1)
                    except Exception:
                        sys.stderr.write(err)
                        sys.exit(1)
                elif decoded.lower() != decoded:
                    sys.stderr.write(err)
                    sys.exit(1)
                unicode_labels.append(decoded)
            else:
                unicode_labels.append(low)
        else:
            nfc = unicodedata.normalize("NFC", lbl)
            if (
                nfc != lbl
                or "." in nfc
                or any(ord(c) <= 0x1F or c in forbidden_domain or unicodedata.category(c) == "Cc" for c in nfc)
                or unicodedata.category(nfc[0]).startswith("M")
                or not check_contextj(nfc)
            ):
                sys.stderr.write(err)
                sys.exit(1)
            unicode_labels.append(nfc)
    if not check_bidi_domain(unicode_labels):
        sys.stderr.write(err)
        sys.exit(1)
    ascii_labels = []
    for ulbl in unicode_labels:
        if not ulbl:
            ascii_labels.append("")
        elif ulbl.isascii():
            ascii_labels.append(ulbl)
        else:
            try:
                ascii_labels.append("xn--" + codecs.encode(ulbl, "punycode").decode("ascii"))
            except Exception:
                sys.stderr.write(err)
                sys.exit(1)
    ascii_domain = ".".join(ascii_labels)
    if not ascii_domain or any(ord(c) <= 0x1F or c in forbidden_domain or unicodedata.category(c) == "Cc" for c in ascii_domain):
        sys.stderr.write(err)
        sys.exit(1)
    labels = ascii_domain.split(".")
    if len(labels) > 1 and labels[-1] == "":
        labels = labels[:-1]
    if not labels:
        sys.stderr.write(err)
        sys.exit(1)
    # WHATWG ends_in_a_number + IPv4 parsing (matches url 2.5.8 InvalidIpv4Address).
    def parse_ipv4_part(part):
        if not part:
            return None
        if part.startswith(("0x", "0X")):
            digits = part[2:]
            if digits == "":
                return 0
            if all(c in "0123456789abcdefABCDEF" for c in digits):
                return int(digits, 16)
            return None
        if all(c in "0123456789" for c in part):
            if len(part) > 1 and part.startswith("0"):
                if all(c in "01234567" for c in part):
                    return int(part, 8)
                return None
            return int(part, 10)
        return None
    last = labels[-1]
    ends_in_number = (
        (bool(last) and all(c in "0123456789" for c in last))
        or (last.startswith(("0x", "0X")) and all(c in "0123456789abcdefABCDEF" for c in last[2:]))
    )
    if ends_in_number:
        if len(labels) > 4:
            sys.stderr.write(err)
            sys.exit(1)
        nums = []
        for part in labels:
            n = parse_ipv4_part(part)
            if n is None:
                sys.stderr.write(err)
                sys.exit(1)
            nums.append(n)
        if any(n > 255 for n in nums[:-1]) or nums[-1] >= (256 ** (5 - len(nums))):
            sys.stderr.write(err)
            sys.exit(1)

def take_val(flag, val, idx):
    if val is not None:
        return val, idx
    if idx + 1 >= len(parts) or parts[idx + 1].startswith("-"):
        nxt = parts[idx + 1] if idx + 1 < len(parts) else "<end>"
        sys.stderr.write(f"ERROR: {flag} in EXTRA_FLARE_ARGS requires a value (got '{nxt}').\n")
        sys.exit(1)
    return parts[idx + 1], idx + 1

has_mem = False
has_disk = False
disk_limit_bytes = None
has_pool = False
pool_kind = None
has_pool_ca = False
has_pool_cert = False
has_pool_key = False
has_pool_token = False
has_prefill_server = False
has_no_prefill_server = False
has_prefill_policy = False
has_prefill_api_key = False
has_multihost = False
core_params = {}

i = 0
while i < len(parts):
    tok = parts[i]
    flag = tok.split("=", 1)[0]
    val = tok.split("=", 1)[1] if "=" in tok else None
    if flag in managed_with_val:
        sys.stderr.write(
            f"ERROR: Do not pass {flag} inside EXTRA_FLARE_ARGS (bypasses pre-stop validation); "
            f"use {managed_with_val[flag]} instead.\n"
        )
        sys.exit(1)
    if flag in managed_bool:
        sys.stderr.write(
            f"ERROR: Do not pass {flag} inside EXTRA_FLARE_ARGS (bypasses pre-stop validation); "
            f"use {managed_bool[flag]} instead.\n"
        )
        sys.exit(1)
    if flag == "--prefix-cache-memory":
        val, i = take_val(flag, val, i)
        mem_bytes = parse_size(val, "--prefix-cache-memory")
        has_mem = mem_bytes > 0
    elif flag == "--prefix-cache-disk":
        val, i = take_val(flag, val, i)
        if not val or val.strip() != val or "\n" in val or "\r" in val or any(unicodedata.category(c) == "Cc" for c in val):
            sys.stderr.write(
                f"ERROR: Invalid --prefix-cache-disk={val!r} in EXTRA_FLARE_ARGS (expected non-empty directory path without leading/trailing whitespace or control characters).\n"
            )
            sys.exit(1)
        chk_p = val
        if chk_p == "~":
            chk_p = os.environ.get("HOME", "")
        elif chk_p.startswith("~/"):
            chk_p = os.path.join(os.environ.get("HOME", ""), chk_p[2:])
        if not os.path.isabs(chk_p):
            chk_p = os.path.join(os.getcwd(), chk_p)
        walk = chk_p
        while walk != "/" and walk.endswith("/"):
            walk = walk[:-1]
        while walk and walk != "/":
            if os.path.islink(walk) and not os.path.isdir(walk):
                sys.stderr.write(
                    f"ERROR: --prefix-cache-disk='{val}' in EXTRA_FLARE_ARGS contains dangling or non-directory symlink '{walk}'.\n"
                )
                sys.exit(1)
            if os.path.exists(walk) and not os.path.isdir(walk):
                sys.stderr.write(
                    f"ERROR: --prefix-cache-disk='{val}' in EXTRA_FLARE_ARGS contains non-directory component '{walk}'.\n"
                )
                sys.exit(1)
            parent = os.path.dirname(walk)
            if parent == walk:
                break
            walk = parent
        has_disk = True
    elif flag == "--prefix-cache-disk-limit":
        val, i = take_val(flag, val, i)
        disk_limit_bytes = parse_size(val, "--prefix-cache-disk-limit")
    elif flag == "--prefix-cache-background-batch-bytes":
        val, i = take_val(flag, val, i)
        batch_bytes = parse_size(val, "--prefix-cache-background-batch-bytes")
        if not ((1 << 20) <= batch_bytes <= (16 << 20)):
            sys.stderr.write(
                f"ERROR: --prefix-cache-background-batch-bytes must be between 1M and 16M (got '{val}' = {batch_bytes} bytes).\n"
            )
            sys.exit(1)
    elif flag == "--prefix-cache-pool":
        val, i = take_val(flag, val, i)
        pool_kind = validate_pool_address(val)
        has_pool = True
    elif flag == "--prefix-cache-pool-ca":
        val, i = take_val(flag, val, i)
        if not val.strip():
            sys.stderr.write("ERROR: --prefix-cache-pool-ca requires a non-empty file path.\n")
            sys.exit(1)
        has_pool_ca = True
    elif flag == "--prefix-cache-pool-cert":
        val, i = take_val(flag, val, i)
        if not val.strip():
            sys.stderr.write("ERROR: --prefix-cache-pool-cert requires a non-empty file path.\n")
            sys.exit(1)
        has_pool_cert = True
    elif flag == "--prefix-cache-pool-key":
        val, i = take_val(flag, val, i)
        if not val.strip():
            sys.stderr.write("ERROR: --prefix-cache-pool-key requires a non-empty file path.\n")
            sys.exit(1)
        has_pool_key = True
    elif flag == "--prefix-cache-pool-token-file":
        val, i = take_val(flag, val, i)
        if not val.strip():
            sys.stderr.write("ERROR: --prefix-cache-pool-token-file requires a non-empty file path.\n")
            sys.exit(1)
        has_pool_token = True
    elif flag == "--prefill-server":
        val, i = take_val(flag, val, i)
        validate_prefill_server_url(val)
        has_prefill_server = True
    elif flag == "--no-prefill-server":
        if val is not None:
            sys.stderr.write(f"ERROR: --no-prefill-server does not accept a value (got '{tok}').\n")
            sys.exit(1)
        has_no_prefill_server = True
    elif flag == "--prefill-handoff-policy":
        val, i = take_val(flag, val, i)
        if val.strip().lower() not in ("fallback", "strict"):
            sys.stderr.write(
                f"ERROR: Invalid --prefill-handoff-policy='{val}' in EXTRA_FLARE_ARGS (expected fallback or strict).\n"
            )
            sys.exit(1)
        has_prefill_policy = True
    elif flag == "--prefill-api-key-file":
        val, i = take_val(flag, val, i)
        if not val.strip():
            sys.stderr.write("ERROR: --prefill-api-key-file requires a non-empty file path.\n")
            sys.exit(1)
        has_prefill_api_key = True
    elif flag in ("--rank", "--hosts", "--rendezvous"):
        val, i = take_val(flag, val, i)
        has_multihost = True
    elif flag == "--core-parameter":
        val, i = take_val(flag, val, i)
        if "=" not in val:
            sys.stderr.write(f"ERROR: Invalid --core-parameter '{val}' in EXTRA_FLARE_ARGS (expected NAME=VALUE).\n")
            sys.exit(1)
        pname, pval_s = val.split("=", 1)
        if not pname:
            sys.stderr.write("ERROR: --core-parameter name in EXTRA_FLARE_ARGS must not be empty.\n")
            sys.exit(1)
        # Match Rust f64::from_str syntax strictly (ASCII digits only, no underscores, no whitespace, finite).
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", pval_s, re.ASCII):
            sys.stderr.write(f"ERROR: Invalid Rust numeric value for --core-parameter '{val}' in EXTRA_FLARE_ARGS.\n")
            sys.exit(1)
        try:
            pval = float(pval_s)
            if not math.isfinite(pval):
                raise ValueError("non-finite")
        except ValueError:
            sys.stderr.write(f"ERROR: Invalid numeric value for --core-parameter '{val}' in EXTRA_FLARE_ARGS.\n")
            sys.exit(1)
        core_params[pname] = pval
    elif flag in ("--mtp-verification-token-budget", "--mtp-max-verification-token-budget"):
        sys.stderr.write(
            f"ERROR: {flag} in EXTRA_FLARE_ARGS is retired in HyperFlare (flare-cli/src/cli.rs:2465-2507); "
            "set FLARE_SPEC_TOKEN_CAPACITY at export time or FLARE_MTP_ADAPTIVE_VERIFICATION at serve time instead.\n"
        )
        sys.exit(1)
    i += 1

# Pool authentication rules (upstream selene/src/pool/options.rs:33-52)
if (has_pool_ca or has_pool_cert or has_pool_key or has_pool_token) and not has_pool:
    sys.stderr.write(
        "ERROR: --prefix-cache-pool-{ca,cert,key,token-file} require --prefix-cache-pool in EXTRA_FLARE_ARGS.\n"
    )
    sys.exit(1)
if has_pool_cert != has_pool_key:
    sys.stderr.write(
        "ERROR: --prefix-cache-pool-cert and --prefix-cache-pool-key must be specified together in EXTRA_FLARE_ARGS.\n"
    )
    sys.exit(1)
if has_pool_ca and pool_kind != "tcp_tls":
    sys.stderr.write(
        "ERROR: --prefix-cache-pool-ca applies only to an encrypted tls:HOST:PORT pool address (selene/src/pool/options.rs).\n"
    )
    sys.exit(1)
if has_pool_cert and pool_kind != "tcp_tls":
    sys.stderr.write(
        "ERROR: --prefix-cache-pool-cert/--prefix-cache-pool-key apply only to an encrypted tls:HOST:PORT pool address (selene/src/pool/options.rs).\n"
    )
    sys.exit(1)
if has_pool_token and pool_kind == "unix":
    sys.stderr.write(
        "ERROR: --prefix-cache-pool-token-file applies only to a network (HOST:PORT or tls:HOST:PORT) pool address, not unix: (selene/src/pool/options.rs).\n"
    )
    sys.exit(1)

# Disaggregated prefill rules (upstream flare-cli/src/cli.rs:1489,2022-2055)
if has_prefill_server and has_no_prefill_server:
    sys.stderr.write(
        "ERROR: --prefill-server cannot be combined with --no-prefill-server in EXTRA_FLARE_ARGS.\n"
    )
    sys.exit(1)
if (has_prefill_policy or has_prefill_api_key) and not has_prefill_server:
    sys.stderr.write(
        "ERROR: --prefill-handoff-policy and --prefill-api-key-file require --prefill-server in EXTRA_FLARE_ARGS.\n"
    )
    sys.exit(1)
if has_prefill_server:
    if not has_pool:
        sys.stderr.write(
            "ERROR: --prefill-server requires --prefix-cache-pool pointing to a shared centralized Selene pool.\n"
        )
        sys.exit(1)
    if kv_codec not in ("", "off"):
        sys.stderr.write(
            f"ERROR: --prefill-server requires FLARE_LOSSLESS_KV_COMPRESSION=off (got '{kv_codec}'; disaggregated handoff uses uncompressed raw KV).\n"
        )
        sys.exit(1)
    if has_multihost:
        sys.stderr.write(
            "ERROR: --prefill-server supports single-host serving only (cannot combine with --rank / --hosts / --rendezvous).\n"
        )
        sys.exit(1)

disk_active = has_disk and (disk_limit_bytes is None or disk_limit_bytes > 0)
positive_offload = 1 if (has_mem or disk_active or has_pool) else 0
print(json.dumps({
    "parts": parts,
    "positive_offload": positive_offload,
    "core_params": core_params,
}))
PY
)" || return 1

  EXTRA_HAS_POSITIVE_OFFLOAD="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["positive_offload"])' "$parsed_json")"
  EXTRA_CORE_PARAMS_JSON="$(python3 -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1])["core_params"]))' "$parsed_json")"
  while IFS= read -r -d '' _tok; do
    EXTRA_ARGS_ARR+=("$_tok")
  done < <(python3 -c '
import json, sys
for p in json.loads(sys.argv[1])["parts"]:
    sys.stdout.buffer.write(p.encode("utf-8") + b"\0")
' "$parsed_json")
  unset _tok
  return 0
}

# Validate runtime overrides, model identity, record-manifest cryptographic binding, rank/SM geometry,
# execution graphs, and codec availability against `flare inspect --all --json` + manifest BEFORE stopping
# any live service. Strictly fail-closed. Populates VALIDATED_SIGNER_FP & VALIDATED_SIGNER_NS on success.
VALIDATED_SIGNER_FP=""
VALIDATED_SIGNER_NS=""
_validate_runtime_core_compat() {
  local flare_bin="$1" package_path="$2" manifest_path="$3" rec_conc="$4" rec_mtp="$5" model_hint="$6" req_conc="$7" req_drafts="$8" adaptive_mode="$9" kv_codec="${10}" is_explicit_pkg="${11:-0}" record_key="${12:-}"
  VALIDATED_SIGNER_FP=""
  VALIDATED_SIGNER_NS=""
  local host_gb10=0
  if _is_gb10_host; then host_gb10=1; fi
  local signer_meta=""
  signer_meta="$(GLIMMER_KV_DTYPE="${GLIMMER_KV_DTYPE:-}" python3 - "$flare_bin" "$package_path" "$manifest_path" "$rec_conc" "$rec_mtp" "$model_hint" "$req_conc" "$req_drafts" "$adaptive_mode" "$kv_codec" "$is_explicit_pkg" "$record_key" "$host_gb10" "${EXTRA_CORE_PARAMS_JSON:-"{}"}" <<'PY'
import hashlib, json, os, re, shutil, subprocess, sys

(flare_bin, pkg, manifest_path, rec_conc, rec_mtp, model_hint,
 req_conc_s, req_drafts_s, adaptive_mode, kv_codec, is_explicit_s, record_key, host_gb10_s,
 extra_core_params_s) = sys.argv[1:]
req_conc = int(req_conc_s) if req_conc_s else None
req_drafts = int(req_drafts_s) if req_drafts_s != "" else None
is_explicit = (is_explicit_s == "1")
host_gb10 = (host_gb10_s == "1")
extra_core_params = json.loads(extra_core_params_s) if extra_core_params_s else {}

def is_strict_int(v):
    return type(v) is int

# 0. Record / manifest integrity & cryptographic canonical-hash verification
manifest = None
has_manifest_file = bool(manifest_path and os.path.isfile(manifest_path))
is_hashed_record = bool(record_key and re.search(r"-[0-9a-f]{10}$", record_key, re.ASCII))

if record_key and record_key != "explicit-package":
    if model_hint == "nano" and record_key.startswith("glimmer-"):
        sys.stderr.write(f"ERROR: Record '{record_key}' is a Glimmer core, not MODEL=nano.\n")
        sys.exit(1)
    if model_hint == "glimmer" and record_key.startswith("nano-"):
        sys.stderr.write(f"ERROR: Record '{record_key}' is a Nano core, not MODEL=glimmer.\n")
        sys.exit(1)

if has_manifest_file:
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if not isinstance(loaded, dict) or not loaded:
                sys.stderr.write(f"ERROR: Core manifest {manifest_path} is empty or not a JSON object.\n")
                sys.exit(1)
            manifest = loaded
    except Exception as exc:
        sys.stderr.write(f"ERROR: Failed to parse manifest {manifest_path}: {exc}\n")
        sys.exit(1)
elif not is_explicit and is_hashed_record:
    sys.stderr.write(
        f"ERROR: Hashed core record '{record_key}' is missing its manifest file ({manifest_path}); "
        "refusing to serve an unverified record. Re-export or pass FLARE_PACKAGE explicitly.\n"
    )
    sys.exit(1)

if manifest is not None:
    if manifest.get("model") != model_hint:
        sys.stderr.write(
            f"ERROR: Core manifest model '{manifest.get('model')}' does not match requested MODEL={model_hint}.\n"
        )
        sys.exit(1)
    mf_core = manifest.get("core_path")
    if not isinstance(mf_core, str) or not mf_core.strip():
        sys.stderr.write(f"ERROR: Core manifest {manifest_path} is missing a valid core_path.\n")
        sys.exit(1)
    if os.path.realpath(mf_core) != os.path.realpath(pkg):
        sys.stderr.write(
            f"ERROR: Record path '{pkg}' does not match manifest core_path '{mf_core}' "
            f"(stale or redirected record '{record_key}'). Re-export or pass FLARE_PACKAGE explicitly.\n"
        )
        sys.exit(1)
    if record_key and record_key != "explicit-package":
        mf_key = manifest.get("record_key")
        if not isinstance(mf_key, str) or mf_key != record_key:
            sys.stderr.write(
                f"ERROR: Core manifest record_key {mf_key!r} is missing or does not match selected record '{record_key}'.\n"
            )
            sys.exit(1)
        rk_l = record_key.lower()
        if rk_l.startswith("glimmer-bf16") and manifest.get("kv_dtype") != "bf16":
            sys.stderr.write(
                f"ERROR: Core manifest kv_dtype '{manifest.get('kv_dtype')}' contradicts record key '{record_key}'.\n"
            )
            sys.exit(1)
        if rk_l.startswith("glimmer-fp8") and manifest.get("kv_dtype") != "fp8":
            sys.stderr.write(
                f"ERROR: Core manifest kv_dtype '{manifest.get('kv_dtype')}' contradicts record key '{record_key}'.\n"
            )
            sys.exit(1)
        if rk_l.startswith("nano-opt1") and manifest.get("flare_mode") != "OPT1":
            sys.stderr.write(
                f"ERROR: Core manifest flare_mode '{manifest.get('flare_mode')}' contradicts record key '{record_key}'.\n"
            )
            sys.exit(1)
        if is_hashed_record:
            canonical = {k: v for k, v in manifest.items() if k not in ("record_key", "core_path")}
            canonical_json = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
            recomputed = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:10]
            expected_hash = record_key[-10:]
            if recomputed != expected_hash:
                sys.stderr.write(
                    f"ERROR: Manifest {manifest_path} fails canonical hash verification "
                    f"(recomputed '{recomputed}' != record key hash '{expected_hash}'); manifest was altered or corrupted.\n"
                )
                sys.exit(1)
manifest = manifest or {}

# Inspect via `flare inspect <pkg> --all --json` (mandatory; strictly fail-closed on any inspect failure).
inspect_data = None
inspect_err = None
if not flare_bin or not os.path.isfile(pkg):
    inspect_err = f"core file '{pkg}' or flare binary unavailable"
else:
    try:
        proc = subprocess.run(
            [flare_bin, "inspect", pkg, "--all", "--json"],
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
            else:
                inspect_err = "flare inspect --all --json returned unexpected JSON structure"
        else:
            stderr_s = (proc.stderr or proc.stdout or "").strip()
            inspect_err = f"flare inspect --all --json exited {proc.returncode}: {stderr_s[:200]}"
    except subprocess.TimeoutExpired:
        inspect_err = "flare inspect --all --json timed out after 15s"
    except json.JSONDecodeError as exc:
        inspect_err = f"flare inspect --all --json returned malformed JSON: {exc}"
    except OSError as exc:
        inspect_err = f"failed to invoke flare inspect: {exc}"

if inspect_err is not None or inspect_data is None:
    sys.stderr.write(
        f"ERROR: Cannot verify compatibility of core '{pkg}' ({inspect_err or 'missing inspection data'}); "
        "refusing to stop running services.\n"
    )
    sys.exit(1)

# 0b. Affirmative, unambiguous inspected model identification (primary fields authoritative; aliases supplementary only)
def norm_ident_token(val):
    if not isinstance(val, str):
        return ""
    s = val.strip()
    if not s:
        return ""
    if s.startswith(("/", "./", "../", "~/")):
        s = os.path.basename(s.rstrip("/"))
    return s.lower()

def extract_prep_args_all(rep_args, flag, preserve_case=False):
    if not isinstance(rep_args, list):
        return []
    vals = []
    i = 0
    while i < len(rep_args):
        tok = rep_args[i]
        if not isinstance(tok, str):
            i += 1
            continue
        if tok == flag and i + 1 < len(rep_args) and isinstance(rep_args[i + 1], str):
            v = rep_args[i + 1].strip()
            vals.append(v if preserve_case else v.lower())
            i += 2
            continue
        if tok.startswith(flag + "="):
            v = tok.split("=", 1)[1].strip()
            vals.append(v if preserve_case else v.lower())
        i += 1
    return vals

def extract_prep_params_all(params, keys, preserve_case=False):
    if not isinstance(params, list):
        return []
    vals = []
    for p in params:
        if not isinstance(p, dict):
            continue
        k = str(p.get("key") or p.get("name") or "").strip().lower()
        if k in keys:
            v = p.get("value")
            if isinstance(v, str) and v.strip():
                s = v.strip()
                vals.append(s if preserve_case else s.lower())
            elif v is not None and type(v) is not bool:
                s = str(v).strip()
                vals.append(s if preserve_case else s.lower())
    return vals

def extract_prep_bool_evidence(rep_args, params, flag, keys, implied_by_flags=()):
    vals = set()
    neg_flag = "--no-" + flag[2:] if flag.startswith("--") else None
    if isinstance(rep_args, list):
        for tok in rep_args:
            if not isinstance(tok, str):
                continue
            tl = tok.strip().lower()
            if tl == flag or tl in (flag + "=true", flag + "=1", flag + "=yes", flag + "=on"):
                vals.add(True)
            elif neg_flag and (tl == neg_flag or tl in (flag + "=false", flag + "=0", flag + "=no", flag + "=off")):
                vals.add(False)
            elif any(tl == imp or tl.startswith(imp + "=") for imp in implied_by_flags):
                vals.add(True)
    if isinstance(params, list):
        for p in params:
            if not isinstance(p, dict):
                continue
            k = str(p.get("key") or p.get("name") or "").strip().lower()
            if k not in keys:
                continue
            v = p.get("value")
            if v is True or (type(v) is int and v == 1) or (isinstance(v, str) and v.strip().lower() in ("true", "1", "yes", "on")):
                vals.add(True)
            elif v is False or (type(v) is int and v == 0) or (isinstance(v, str) and v.strip().lower() in ("false", "0", "no", "off", "")):
                vals.add(False)
            elif v is not None:
                sys.stderr.write(
                    f"ERROR: Invalid boolean value {v!r} for preparation parameter '{k}'.\n"
                )
                sys.exit(1)
    return vals

prep = inspect_data.get("preparation") if isinstance(inspect_data.get("preparation"), dict) else {}
rebuild = inspect_data.get("rebuild") if isinstance(inspect_data.get("rebuild"), dict) else {}
mdl = inspect_data.get("model") if isinstance(inspect_data.get("model"), dict) else {}

prep_recipe = str(prep.get("recipe") or "").strip().lower()
rebuild_recipe = str(rebuild.get("recipe") or "").strip().lower()
if prep_recipe and rebuild_recipe and prep_recipe != rebuild_recipe:
    sys.stderr.write(
        f"ERROR: Contradictory recipe metadata between preparation ('{prep_recipe}') and rebuild ('{rebuild_recipe}').\n"
    )
    sys.exit(1)
recipe = prep_recipe or rebuild_recipe

# Upstream recipes emit a 64-char SHA-256 hex digest in model.identity (mistral5/bootstrap.py, muse_glimmer/bootstrap.py, describe.rs:125).
# Treat SHA-256 hex digests as opaque content identities (neither rejected nor counted as semantic family evidence);
# still validate non-digest textual identities as authoritative primary identifiers.
ident_tok = norm_ident_token(mdl.get("identity"))
ident_is_digest = bool(re.fullmatch(r"[0-9a-f]{64}", ident_tok, re.ASCII))

primary_ids = []
for _raw_id in (prep.get("checkpoint_repository"), rebuild.get("checkpoint_repository"), mdl.get("model_id")):
    _tok = norm_ident_token(_raw_id)
    if _tok and _tok not in primary_ids:
        primary_ids.append(_tok)
if ident_tok and not ident_is_digest and ident_tok not in primary_ids:
    primary_ids.append(ident_tok)

served_names_raw = mdl.get("served_names")
aliases = [norm_ident_token(s) for s in (served_names_raw if isinstance(served_names_raw, list) else [])]
aliases = [a for a in aliases if a]

re_glimmer = re.compile(r"(?<![a-z0-9])(muse[-_ ]?glimmer|glimmer)(?![a-z0-9])", re.ASCII)
re_nano_full = re.compile(r"(?<![a-z0-9])(nemochonk[-_ ]nano|mistral5[-_ ]nano)(?![a-z0-9])", re.ASCII)
re_nano_tok = re.compile(r"(?<![a-z0-9])nano(?![a-z0-9])", re.ASCII)
re_flash_tok = re.compile(r"(?<![a-z0-9])flash(?![a-z0-9])", re.ASCII)

def token_is_nano(t):
    if re_glimmer.search(t) or re_flash_tok.search(t):
        return False
    return bool(re_nano_full.search(t) or (recipe == "mistral5" and re_nano_tok.search(t)))

def token_is_glimmer(t):
    if re_nano_full.search(t) or re_flash_tok.search(t):
        return False
    return bool(re_glimmer.search(t))

if model_hint == "nano":
    valid_nano_recipes = ("mistral5", "nemochonk_nano", "nemochonk-nano", "mistral5_nano", "mistral5-nano")
    if recipe and recipe not in valid_nano_recipes:
        sys.stderr.write(f"ERROR: Inspected core '{pkg}' has recipe '{recipe}', not Mistral 5 Nano.\n")
        sys.exit(1)
    # Every non-empty primary identifier MUST be consistent with Nano (aliases cannot override a contradictory primary like Qwen3.8).
    for pid in primary_ids:
        if pid == "model-stage-nano":
            continue
        if not token_is_nano(pid):
            sys.stderr.write(
                f"ERROR: Inspected core '{pkg}' has contradictory/unrecognized primary identity '{pid}' for MODEL=nano.\n"
            )
            sys.exit(1)
    if any(re_glimmer.search(a) or re_flash_tok.search(a) for a in aliases):
        sys.stderr.write(
            f"ERROR: Inspected core '{pkg}' advertises non-Nano alias in served_names={aliases}.\n"
        )
        sys.exit(1)
    has_primary_authority = bool(recipe) or any(pid != "model-stage-nano" and token_is_nano(pid) for pid in primary_ids)
    has_affirmative_nano = any(token_is_nano(x) for x in primary_ids + aliases)
    if not (has_primary_authority and has_affirmative_nano):
        sys.stderr.write(
            f"ERROR: Inspected core '{pkg}' lacks consistent authoritative Mistral 5 Nano identity "
            f"(recipe='{recipe or 'none'}', primary={primary_ids}, served_names={aliases}).\n"
        )
        sys.exit(1)
elif model_hint == "glimmer":
    valid_glimmer_recipes = ("muse_glimmer", "muse-glimmer", "muse_glimmer_1_5")
    if recipe and recipe not in valid_glimmer_recipes:
        sys.stderr.write(f"ERROR: Inspected core '{pkg}' has recipe '{recipe}', not Muse Glimmer 1.5.\n")
        sys.exit(1)
    for pid in primary_ids:
        if pid == "model-stage-glimmer":
            continue
        if not token_is_glimmer(pid):
            sys.stderr.write(
                f"ERROR: Inspected core '{pkg}' has contradictory/unrecognized primary identity '{pid}' for MODEL=glimmer.\n"
            )
            sys.exit(1)
    if any(re_nano_full.search(a) or re_flash_tok.search(a) for a in aliases):
        sys.stderr.write(
            f"ERROR: Inspected core '{pkg}' advertises non-Glimmer alias in served_names={aliases}.\n"
        )
        sys.exit(1)
    has_primary_authority = (recipe in valid_glimmer_recipes) or any(pid != "model-stage-glimmer" and token_is_glimmer(pid) for pid in primary_ids)
    has_affirmative_glimmer = (recipe in valid_glimmer_recipes) or any(token_is_glimmer(x) for x in primary_ids + aliases)
    if not (has_primary_authority and has_affirmative_glimmer):
        sys.stderr.write(
            f"ERROR: Inspected core '{pkg}' lacks consistent authoritative Muse Glimmer 1.5 identity "
            f"(recipe='{recipe or 'none'}', primary={primary_ids}, served_names={aliases}).\n"
        )
        sys.exit(1)

# 0c. Independent precision evidence validation across BOTH preparation AND deprecated rebuild metadata
# (reproduction_args + structured parameters; runtime_core.proto:141-190, describe.rs:121-122).
rep_args = []
if isinstance(prep.get("reproduction_args"), list):
    rep_args.extend(prep["reproduction_args"])
if isinstance(rebuild.get("reproduction_args"), list):
    rep_args.extend(rebuild["reproduction_args"])

params = []
if isinstance(prep.get("parameters"), list):
    params.extend(prep["parameters"])
if rebuild:
    for _rk in (
        "native_dense_activations",
        "online_mxfp8",
        "kv_cache_dtype",
        "gdp_quantization",
        "dense_quantization",
        "moe_w2_compact",
        "lm_head_quantization",
        "steering_sidecar",
        "no_gpu_kv_codec",
    ):
        if _rk in rebuild and rebuild[_rk] is not None:
            params.append({"key": _rk, "value": rebuild[_rk]})
    _rscope = rebuild.get("online_mxfp8_scope")
    if isinstance(_rscope, str) and _rscope.strip():
        params.append({"key": "online_mxfp8_scope", "value": _rscope.strip()})

kv_evidence = set(extract_prep_args_all(rep_args, "--kv-cache-dtype")) | set(extract_prep_params_all(params, ("kv_cache_dtype", "kv_dtype")))
if len(kv_evidence) > 1:
    sys.stderr.write(
        f"ERROR: Contradictory KV cache dtype evidence in inspected preparation metadata: {sorted(kv_evidence)}.\n"
    )
    sys.exit(1)
expected_kv = manifest.get("kv_dtype")
if not expected_kv and record_key:
    rk_l = record_key.lower()
    if rk_l.startswith("glimmer-bf16"):
        expected_kv = "bf16"
    elif rk_l.startswith("glimmer-fp8"):
        expected_kv = "fp8"
if not expected_kv and model_hint == "glimmer":
    env_kv = os.environ.get("GLIMMER_KV_DTYPE", "").strip().lower()
    if env_kv in ("bf16", "fp8"):
        expected_kv = env_kv
if kv_evidence:
    inspected_kv = next(iter(kv_evidence))
    if expected_kv and inspected_kv != expected_kv:
        sys.stderr.write(
            f"ERROR: Inspected core uses KV cache dtype '{inspected_kv}', contradicting expected '{expected_kv}' "
            f"for record '{record_key}'.\n"
        )
        sys.exit(1)

# Cross-check physical TP1 Muse Glimmer target KV cache layout & encoding (muse_glimmer/recipe.py:93-115, contract.py:21-46).
# Catches FP8 cores masquerading under BF16 records even when preparation metadata omits or spoofs kv_cache_dtype.
if model_hint == "glimmer":
    phys_kv_evidence = set()
    contract_obj = inspect_data.get("contract") if isinstance(inspect_data.get("contract"), dict) else {}
    mc_obj = contract_obj.get("model_contract") if isinstance(contract_obj.get("model_contract"), dict) else {}
    mc_cache = mc_obj.get("cache") if isinstance(mc_obj.get("cache"), dict) else {}
    cl_obj = mc_cache.get("codec_layout") if isinstance(mc_cache.get("codec_layout"), dict) else {}
    cl_fields = cl_obj.get("fields") if isinstance(cl_obj.get("fields"), list) else []
    re_glimmer_target_kv = re.compile(r"^cache\.layer[0-9]+\.(key|value)$", re.ASCII)
    for fld in cl_fields:
        if not isinstance(fld, dict):
            continue
        buf = fld.get("buffer")
        if not (isinstance(buf, str) and re_glimmer_target_kv.match(buf)):
            continue
        flen = fld.get("length")
        fenc = fld.get("encoding")
        fld_dtypes = set()
        if flen is not None:
            if not is_strict_int(flen) or flen not in (32768, 65536):
                sys.stderr.write(
                    f"ERROR: Unexpected target KV codec_layout field length for '{buf}' (length={flen!r}; expected 32768 for fp8 or 65536 for bf16).\n"
                )
                sys.exit(1)
            fld_dtypes.add("fp8" if flen == 32768 else "bf16")
        if fenc is not None:
            if type(fenc) is bool:
                sys.stderr.write(
                    f"ERROR: Invalid boolean encoding for target KV codec_layout field '{buf}' (encoding={fenc!r}).\n"
                )
                sys.exit(1)
            if fenc in (0, 42, "BYTES", "RAW", "FP8_PAGE_512"):
                fld_dtypes.add("fp8")
            elif fenc in (2, "BFLOAT16"):
                fld_dtypes.add("bf16")
            else:
                sys.stderr.write(
                    f"ERROR: Unexpected target KV codec_layout field encoding for '{buf}' (encoding={fenc!r}; expected FP8 [0/42/BYTES/RAW/FP8_PAGE_512] or BF16 [2/BFLOAT16]).\n"
                )
                sys.exit(1)
        if len(fld_dtypes) > 1:
            sys.stderr.write(
                f"ERROR: Contradictory target KV codec_layout field '{buf}' (length={flen!r}, encoding={fenc!r}).\n"
            )
            sys.exit(1)
        phys_kv_evidence.update(fld_dtypes)
    if len(phys_kv_evidence) > 1:
        sys.stderr.write(
            f"ERROR: Mixed FP8/BF16 target KV codec_layout fields in inspected Glimmer core: {sorted(phys_kv_evidence)}.\n"
        )
        sys.exit(1)
    top_cache = inspect_data.get("cache") if isinstance(inspect_data.get("cache"), dict) else {}
    kv_page_bytes = top_cache.get("kv_page_bytes")
    page_tokens = top_cache.get("page_tokens")
    if is_strict_int(kv_page_bytes) and kv_page_bytes > 0 and (page_tokens is None or page_tokens == 128):
        # TP1 Muse Glimmer target global KV is 13 layers x 2 planes x 128 tok x 2 heads x 128 dim:
        #   FP8 = 851,968 B; BF16 = 1,703,936 B (with optional smaller DFlash draft KV if present).
        if kv_page_bytes < 1703936:
            phys_kv_evidence.add("fp8")
        else:
            phys_kv_evidence.add("bf16")
    if len(phys_kv_evidence) > 1:
        sys.stderr.write(
            f"ERROR: Contradictory Glimmer target KV cache geometry vs codec_layout encoding: {sorted(phys_kv_evidence)}.\n"
        )
        sys.exit(1)
    if phys_kv_evidence:
        phys_kv = next(iter(phys_kv_evidence))
        if kv_evidence and phys_kv not in kv_evidence:
            sys.stderr.write(
                f"ERROR: Inspected Glimmer physical KV cache layout is '{phys_kv}', contradicting preparation metadata {sorted(kv_evidence)}.\n"
            )
            sys.exit(1)
        if expected_kv and phys_kv != expected_kv:
            sys.stderr.write(
                f"ERROR: Inspected Glimmer physical KV cache layout is '{phys_kv}' (kv_page_bytes={kv_page_bytes!r}), "
                f"contradicting expected '{expected_kv}' for record '{record_key}'.\n"
            )
            sys.exit(1)

gdp_evidence = set(extract_prep_args_all(rep_args, "--gdp-quantization")) | set(extract_prep_params_all(params, ("gdp_quantization", "gdp_quant")))
if len(gdp_evidence) > 1:
    sys.stderr.write(f"ERROR: Contradictory GDP quantization evidence in preparation metadata: {sorted(gdp_evidence)}.\n")
    sys.exit(1)
dense_evidence = set(extract_prep_args_all(rep_args, "--dense-quantization")) | set(extract_prep_params_all(params, ("dense_quantization", "dense_quant")))
if len(dense_evidence) > 1:
    sys.stderr.write(f"ERROR: Contradictory dense quantization evidence in preparation metadata: {sorted(dense_evidence)}.\n")
    sys.exit(1)
w2_evidence = set(extract_prep_args_all(rep_args, "--moe-w2-compact")) | set(extract_prep_params_all(params, ("moe_w2_compact",)))
if len(w2_evidence) > 1:
    sys.stderr.write(f"ERROR: Contradictory --moe-w2-compact evidence in preparation metadata: {sorted(w2_evidence)}.\n")
    sys.exit(1)
lm_head_evidence = set(extract_prep_args_all(rep_args, "--lm-head-quantization")) | set(extract_prep_params_all(params, ("lm_head_quantization", "lm_head_quant")))
if len(lm_head_evidence) > 1:
    sys.stderr.write(f"ERROR: Contradictory --lm-head-quantization evidence in preparation metadata: {sorted(lm_head_evidence)}.\n")
    sys.exit(1)
native_dense_act_evidence = extract_prep_bool_evidence(
    rep_args, params, "--native-dense-activations", ("native_dense_activations",)
)
if len(native_dense_act_evidence) > 1:
    sys.stderr.write("ERROR: Contradictory --native-dense-activations evidence in preparation metadata.\n")
    sys.exit(1)
online_mxfp8_evidence = extract_prep_bool_evidence(
    rep_args, params, "--online-mxfp8", ("online_mxfp8",), implied_by_flags=("--online-mxfp8-scope",)
)
if len(online_mxfp8_evidence) > 1:
    sys.stderr.write("ERROR: Contradictory --online-mxfp8 evidence in preparation metadata.\n")
    sys.exit(1)
online_mxfp8_scope_evidence = set(extract_prep_args_all(rep_args, "--online-mxfp8-scope")) | set(
    extract_prep_params_all(params, ("online_mxfp8_scope",))
)
if len(online_mxfp8_scope_evidence) > 1:
    sys.stderr.write(
        f"ERROR: Contradictory online_mxfp8_scope evidence in preparation metadata: {sorted(online_mxfp8_scope_evidence)}.\n"
    )
    sys.exit(1)
for _sc in online_mxfp8_scope_evidence:
    if _sc not in ("", "all"):
        if False in online_mxfp8_evidence or True not in online_mxfp8_evidence:
            sys.stderr.write(
                f"ERROR: online_mxfp8_scope='{_sc}' requires online_mxfp8=true (hyperflare_recipes/parameters.py:426-433).\n"
            )
            sys.exit(1)

steering_path_evidence = set(extract_prep_args_all(rep_args, "--steering-sidecar", preserve_case=True)) | set(
    extract_prep_params_all(params, ("steering_sidecar",), preserve_case=True)
)
if len(steering_path_evidence) > 1:
    sys.stderr.write(
        f"ERROR: Contradictory --steering-sidecar evidence in preparation metadata: {sorted(steering_path_evidence)}.\n"
    )
    sys.exit(1)
steering_sha_evidence = set(
    extract_prep_params_all(params, ("mistral5.steering_sidecar_sha256", "muse_glimmer.steering_sidecar_sha256"))
)
if len(steering_sha_evidence) > 1:
    sys.stderr.write(
        f"ERROR: Contradictory steering_sidecar_sha256 evidence in preparation metadata: {sorted(steering_sha_evidence)}.\n"
    )
    sys.exit(1)

# Validate --core-parameter overrides against contract.model_contract.core_parameters (including legacy steering_scale contracts).
declared_core_params = {}
if isinstance(inspect_data.get("contract"), dict):
    _mc_cp = inspect_data["contract"].get("model_contract")
    if isinstance(_mc_cp, dict) and isinstance(_mc_cp.get("core_parameters"), list):
        for _cp in _mc_cp["core_parameters"]:
            if isinstance(_cp, dict) and isinstance(_cp.get("name"), str) and _cp["name"]:
                declared_core_params[_cp["name"]] = _cp
for _pname, _pval in extra_core_params.items():
    if _pname not in declared_core_params:
        sys.stderr.write(
            f"ERROR: --core-parameter '{_pname}' is not declared by this core's contract (declared: {sorted(declared_core_params)}).\n"
        )
        sys.exit(1)
    _rng = declared_core_params[_pname].get("range")
    if isinstance(_rng, dict):
        _rmin, _rmax = _rng.get("min"), _rng.get("max")
        if (isinstance(_rmin, (int, float)) and _pval < _rmin) or (isinstance(_rmax, (int, float)) and _pval > _rmax):
            sys.stderr.write(
                f"ERROR: --core-parameter '{_pname}={_pval}' is outside declared range [{_rmin}, {_rmax}].\n"
            )
            sys.exit(1)

expect_lossless_target = (manifest.get("lossless_target") is True) or (
    not manifest and bool(record_key) and (
        record_key.lower().startswith("nano-opt1") or record_key.lower().startswith("glimmer-bf16")
    )
)
if expect_lossless_target:
    for v in gdp_evidence:
        if v not in ("", "off", "none", "checkpoint"):
            sys.stderr.write(
                f"ERROR: Inspected core uses lossy GDP quantization '{v}', contradicting lossless target record '{record_key}'.\n"
            )
            sys.exit(1)
    for v in dense_evidence:
        if v not in ("", "off", "none", "checkpoint"):
            sys.stderr.write(
                f"ERROR: Inspected core uses lossy dense quantization '{v}', contradicting lossless target record '{record_key}'.\n"
            )
            sys.exit(1)
    for v in w2_evidence:
        if v not in ("", "off", "none", "e4m1"):
            sys.stderr.write(
                f"ERROR: Inspected core uses lossy --moe-w2-compact '{v}', contradicting lossless target record '{record_key}'.\n"
            )
            sys.exit(1)
    for v in lm_head_evidence:
        if v not in ("", "off", "none", "checkpoint", "bf16", "bf12"):
            sys.stderr.write(
                f"ERROR: Inspected core uses lossy --lm-head-quantization '{v}', contradicting lossless target record '{record_key}'.\n"
            )
            sys.exit(1)
    if True in native_dense_act_evidence:
        sys.stderr.write(
            f"ERROR: Inspected core enables lossy --native-dense-activations, contradicting lossless target record '{record_key}'.\n"
        )
        sys.exit(1)
    if True in online_mxfp8_evidence:
        sys.stderr.write(
            f"ERROR: Inspected core enables lossy --online-mxfp8, contradicting lossless target record '{record_key}'.\n"
        )
        sys.exit(1)
    # Upstream treats --steering-sidecar <VALUE> strictly as a file path (even "off"/"none"); any non-empty value alters target outputs.
    if any(bool(v) for v in steering_path_evidence) or any(bool(v) for v in steering_sha_evidence):
        sys.stderr.write(
            f"ERROR: Inspected core embeds a steering sidecar ({sorted(steering_path_evidence | steering_sha_evidence)}), "
            f"contradicting lossless target record '{record_key}'.\n"
        )
        sys.exit(1)
    # Legacy steering-enabled core without preparation metadata: nonzero steering_scale (default or --core-parameter override) alters target outputs.
    if "steering_scale" in declared_core_params:
        _def_scale = declared_core_params["steering_scale"].get("default_value", 0.0)
        _eff_scale = extra_core_params.get("steering_scale", _def_scale)
        if isinstance(_eff_scale, (int, float)) and _eff_scale != 0.0:
            sys.stderr.write(
                f"ERROR: Inspected core activates steering_scale={_eff_scale}, contradicting lossless target record '{record_key}'.\n"
            )
            sys.exit(1)
    elif "steering_scale" in extra_core_params and extra_core_params["steering_scale"] != 0.0:
        sys.stderr.write(
            f"ERROR: --core-parameter steering_scale={extra_core_params['steering_scale']} alters target outputs, "
            f"contradicting lossless target record '{record_key}'.\n"
        )
        sys.exit(1)
if manifest and w2_evidence:
    mf_w2 = str(manifest.get("moe_w2_compact") or "").strip().lower()
    insp_w2 = next(iter(w2_evidence))
    if insp_w2 not in ("", "off", "none") and mf_w2 != insp_w2:
        sys.stderr.write(
            f"ERROR: Inspected --moe-w2-compact '{insp_w2}' contradicts manifest moe_w2_compact '{mf_w2}'.\n"
        )
        sys.exit(1)

# 0d. Mandatory single-rank (--gpus 0) & SM architecture check (deployment_select/plan.rs:120-133)
def parse_arch(raw_arch):
    if isinstance(raw_arch, list) and len(raw_arch) == 2 and is_strict_int(raw_arch[0]) and is_strict_int(raw_arch[1]):
        if raw_arch[0] > 0 and raw_arch[1] >= 0:
            return (raw_arch[0], raw_arch[1])
        return "INVALID"
    if isinstance(raw_arch, str):
        m = re.fullmatch(r'(?:sm_)?([0-9]+)\.([0-9]+)', raw_arch.strip().lower(), re.ASCII)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        m2 = re.fullmatch(r'sm_([0-9]+)([0-9])', raw_arch.strip().lower(), re.ASCII)
        if m2:
            return (int(m2.group(1)), int(m2.group(2)))
        return "INVALID"
    return "INVALID"

def detect_host_arch():
    nsmi = shutil.which("nvidia-smi")
    if nsmi:
        try:
            p = subprocess.run(
                [nsmi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5, check=False,
            )
            if p.returncode == 0:
                first = (p.stdout.splitlines()[0].strip() if p.stdout.splitlines() else "")
                m = re.fullmatch(r'([0-9]+)\.([0-9]+)', first, re.ASCII)
                if m:
                    return (int(m.group(1)), int(m.group(2)))
        except Exception:
            pass
        try:
            p = subprocess.run(
                [nsmi, "--query-gpu=name", "--format=csv,noheader"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5, check=False,
            )
            if p.returncode == 0:
                first = (p.stdout.splitlines()[0].strip() if p.stdout.splitlines() else "")
                if re.search(r'(^|[^A-Za-z0-9])GB10([^A-Za-z0-9]|$)', first, re.ASCII):
                    return (12, 1)
        except Exception:
            pass
    if host_gb10:
        return (12, 1)
    return (12, 1)

ranks = inspect_data.get("ranks")
if not isinstance(ranks, list) or len(ranks) != 1 or not isinstance(ranks[0], dict):
    rcount = len(ranks) if isinstance(ranks, list) else "missing"
    sys.stderr.write(
        f"ERROR: Core '{pkg}' requires {rcount} rank(s) (missing or non-single-rank metadata), "
        "but launcher targets a single GPU (--gpus 0).\n"
    )
    sys.exit(1)
rank0 = ranks[0]
if "architecture" not in rank0 or rank0["architecture"] is None:
    sys.stderr.write(f"ERROR: Core '{pkg}' rank 0 is missing required SM architecture metadata.\n")
    sys.exit(1)
core_arch = parse_arch(rank0["architecture"])
if core_arch == "INVALID":
    sys.stderr.write(f"ERROR: Core rank 0 has invalid architecture metadata: {rank0['architecture']!r}.\n")
    sys.exit(1)
host_arch = detect_host_arch()
if host_arch is not None and core_arch != host_arch:
    sys.stderr.write(
        f"ERROR: Core rank 0 requires SM{core_arch[0]}{core_arch[1]}, "
        f"but local GPU 0 is SM{host_arch[0]}{host_arch[1]}.\n"
    )
    sys.exit(1)

# 1. Concurrency check (upstream selection.rs:202-206,357-359: execution rank max_active is authoritative, 1..=64)
rank_ma = None
if "max_active" in rank0 and rank0["max_active"] is not None:
    if not is_strict_int(rank0["max_active"]) or not (1 <= rank0["max_active"] <= 64):
        sys.stderr.write(
            f"ERROR: Core rank 0 has invalid max_active={rank0['max_active']!r} (expected integer 1..64).\n"
        )
        sys.exit(1)
    rank_ma = rank0["max_active"]
model_ma = None
if isinstance(mdl, dict) and "max_active" in mdl and mdl["max_active"] is not None:
    if not is_strict_int(mdl["max_active"]) or not (1 <= mdl["max_active"] <= 64):
        sys.stderr.write(
            f"ERROR: Core model metadata has invalid max_active={mdl['max_active']!r} (expected integer 1..64).\n"
        )
        sys.exit(1)
    model_ma = mdl["max_active"]

if rank_ma is not None and model_ma is not None:
    max_active = min(rank_ma, model_ma)
elif rank_ma is not None:
    max_active = rank_ma
elif model_ma is not None:
    max_active = model_ma
elif is_strict_int(manifest.get("max_concurrency")) and 1 <= manifest["max_concurrency"] <= 64:
    max_active = manifest["max_concurrency"]
elif rec_conc.isascii() and rec_conc.isdigit() and 1 <= int(rec_conc) <= 64:
    max_active = int(rec_conc)
else:
    max_active = None

if req_conc is not None:
    if max_active is None:
        sys.stderr.write(
            f"ERROR: Cannot verify requested serve concurrency ({req_conc}): core maximum concurrency is unknown.\n"
        )
        sys.exit(1)
    if req_conc > max_active:
        sys.stderr.write(
            f"ERROR: Requested serve concurrency ({req_conc}) exceeds this core's captured rank maximum ({max_active}). "
            f"Re-export with FLARE_MAX_CONCURRENCY>={req_conc} or lower serve concurrency.\n"
        )
        sys.exit(1)

eff_active = req_conc if req_conc is not None else max_active
prepared_pow2 = (1 << (max_active - 1).bit_length()) if (max_active is not None and max_active >= 1) else None

# 2. Strict execution graph inventory & geometry check (exact upstream protobuf.rs:35-46, speculation.rs:33-43, selection.rs:235-309,385-493)
exec_graphs = rank0.get("execution_graphs")
if not isinstance(exec_graphs, list):
    sys.stderr.write(
        f"ERROR: Core '{pkg}' rank 0 is missing execution_graphs inventory from 'flare inspect --all --json'.\n"
    )
    sys.exit(1)

spec = inspect_data.get("speculation") if isinstance(inspect_data.get("speculation"), dict) else {}
def validate_widths_list(wlist, label="speculation.widths"):
    if not isinstance(wlist, list) or any(not (is_strict_int(w) and w >= 1) for w in wlist):
        sys.stderr.write(f"ERROR: Invalid {label} metadata: {wlist!r}.\n")
        sys.exit(1)
    if wlist and (wlist[0] != 1 or any(wlist[i] >= wlist[i + 1] for i in range(len(wlist) - 1))):
        sys.stderr.write(
            f"ERROR: Invalid {label}={wlist!r} (speculative widths must be strictly increasing positive integers starting with 1; speculation.rs:33-43).\n"
        )
        sys.exit(1)

raw_widths_list = None
if "widths" in spec and spec["widths"] is not None:
    validate_widths_list(spec["widths"])
    raw_widths_list = list(spec["widths"])

spec_tc = None
if "token_capacity" in spec and spec["token_capacity"] is not None:
    if not is_strict_int(spec["token_capacity"]) or spec["token_capacity"] < 0:
        sys.stderr.write(f"ERROR: Invalid speculation.token_capacity metadata: {spec['token_capacity']!r}.\n")
        sys.exit(1)
    spec_tc = spec["token_capacity"]
if raw_widths_list and spec_tc == 0:
    sys.stderr.write("ERROR: Invalid speculation metadata: speculative token_capacity must be positive when widths are present (selection.rs:238).\n")
    sys.exit(1)

captured_fixed = None
if "fixed_width" in spec and spec["fixed_width"] is not None:
    fw = spec["fixed_width"]
    if not is_strict_int(fw) or fw < 1:
        sys.stderr.write(f"ERROR: Invalid speculation.fixed_width={fw!r} (expected positive integer or null).\n")
        sys.exit(1)
    if raw_widths_list is not None and fw not in raw_widths_list:
        sys.stderr.write(
            f"ERROR: Invalid speculation.fixed_width={fw}: fixed verification width is outside captured widths {raw_widths_list} (selection.rs:245).\n"
        )
        sys.exit(1)
    captured_fixed = fw

def norm_draft_source(ds):
    if ds is None or ds == "":
        return 0
    if type(ds) is bool:
        return -1
    if ds in (0, "NO_DRAFT", "NONE", "DRAFT_SOURCE_NONE", "DRAFT_SOURCE_UNSPECIFIED", "UNSPECIFIED"):
        return 0
    if ds in (1, "MTP", "DRAFT_SOURCE_MTP"):
        return 1
    if ds in (2, "COPY_DRAFT", "DRAFT_SOURCE_COPY_DRAFT"):
        return 2
    return -1

def is_mtp_draft_source(ds):
    return norm_draft_source(ds) == 1

def is_valid_spec_draft_source(ds):
    return norm_draft_source(ds) in (1, 2)

# Resolve effective MTP widths (selection.rs:256-274) when COPY_DRAFT graphs are present.
has_copy_graphs = any(
    isinstance(g, dict) and norm_draft_source(g.get("draft_source")) == 2
    for g in exec_graphs
)
if raw_widths_list is not None and has_copy_graphs:
    eff_widths = [
        w for w in raw_widths_list
        if any(
            isinstance(g, dict)
            and g.get("kind") == "speculative"
            and is_mtp_draft_source(g.get("draft_source"))
            and g.get("token_capacity") == w
            for g in exec_graphs
        )
    ]
    if eff_widths:
        validate_widths_list(eff_widths, "MTP speculative widths")
    eff_widths_set = set(eff_widths)
elif raw_widths_list is not None:
    eff_widths = raw_widths_list
    eff_widths_set = set(raw_widths_list)
else:
    eff_widths = None
    eff_widths_set = None

if captured_fixed is not None and eff_widths_set is not None and captured_fixed not in eff_widths_set:
    captured_fixed = None

# Compute upstream speculative_max_batch (selection.rs:288-294) when batch_capacity metadata is present.
spec_max_batch = None
if eff_active is not None:
    mtp_bcs = [
        g["batch_capacity"]
        for g in exec_graphs
        if isinstance(g, dict)
        and g.get("kind") == "speculative"
        and is_mtp_draft_source(g.get("draft_source"))
        and is_strict_int(g.get("batch_capacity"))
        and g["batch_capacity"] >= eff_active
    ]
    spec_max_batch = min(mtp_bcs) if mtp_bcs else eff_active

mdl_prefill_chunk = mdl.get("prefill_chunk_size") if isinstance(mdl, dict) else None
if not (is_strict_int(mdl_prefill_chunk) and mdl_prefill_chunk > 0):
    mdl_prefill_chunk = None

VALID_GRAPH_KINDS = {
    "init", "restore", "snapshot", "prefill", "terminal_prefill", "scored_prefill",
    "decode", "speculative", "mixed", "resume", "vision",
    "diffusion_encode", "diffusion_denoise", "diffusion_decode",
    "audio_encode", "encode",
}
LIFECYCLE_KINDS = ("init", "restore", "snapshot", "resume")
TEXT_FORWARD_KINDS = ("prefill", "terminal_prefill", "scored_prefill", "resume", "decode", "speculative", "mixed")
DIFFUSION_KINDS = ("diffusion_encode", "diffusion_denoise", "diffusion_decode")
REQUEST_LANES = 64
I32_MAX = 2147483647

found_ordinary = False
all_mtp_depths = []
seen_graph_names = set()
seen_graph_variants = set()
saw_diffusion = False
saw_encode = False
saw_text = False
saw_vision = False
saw_text_lifecycle = False

for g in exec_graphs:
    if not isinstance(g, dict):
        sys.stderr.write("ERROR: Malformed non-object entry in execution_graphs.\n")
        sys.exit(1)
    gname = g.get("name")
    if gname is not None:
        if not isinstance(gname, str) or not gname:
            sys.stderr.write(f"ERROR: Invalid execution_graphs entry name: {gname!r}.\n")
            sys.exit(1)
        if gname in seen_graph_names:
            sys.stderr.write(f"ERROR: Duplicate execution_graphs entry name '{gname}'.\n")
            sys.exit(1)
        seen_graph_names.add(gname)
    se = g.get("speculation_enabled")
    if se is not None and type(se) is not bool:
        sys.stderr.write(
            f"ERROR: Malformed execution_graphs entry: speculation_enabled must be bool or null (got {se!r}).\n"
        )
        sys.exit(1)
    kind = g.get("kind")
    if not isinstance(kind, str) or kind not in VALID_GRAPH_KINDS:
        sys.stderr.write(
            f"ERROR: Unsupported execution_graphs kind={kind!r} (execution/manifest.rs:157-180).\n"
        )
        sys.exit(1)
    if kind in DIFFUSION_KINDS:
        saw_diffusion = True
    elif kind == "encode":
        saw_encode = True
    elif kind == "vision":
        saw_vision = True
    elif kind in TEXT_FORWARD_KINDS:
        saw_text = True
    else:
        saw_text_lifecycle = True
    if "sampling_mode" in g:
        if g["sampling_mode"] != "general":
            sys.stderr.write(
                f"ERROR: Unsupported execution_graphs sampling_mode={g['sampling_mode']!r} (only 'general' is valid; execution/manifest.rs:142-154).\n"
            )
            sys.exit(1)
    # Upstream selection.rs:478-479 rejects disabled speculative graphs and speculative-enabled decode graphs.
    if kind == "speculative" and se is False:
        sys.stderr.write(
            "ERROR: Invalid execution_graphs entry: speculative graph has speculation_enabled=false (rejected by HyperFlare).\n"
        )
        sys.exit(1)
    if kind == "decode" and se is True:
        sys.stderr.write(
            "ERROR: Invalid execution_graphs entry: decode graph has speculation_enabled=true (rejected by HyperFlare).\n"
        )
        sys.exit(1)
    if kind == "mixed" and se is None:
        sys.stderr.write(
            "ERROR: Invalid execution_graphs entry: mixed graph must declare boolean speculation_enabled (selection.rs:403).\n"
        )
        sys.exit(1)
    if (kind in DIFFUSION_KINDS or kind == "encode") and se is True:
        sys.stderr.write(
            f"ERROR: Invalid {kind} graph entry: speculation_enabled must not be true (selection.rs:425-445).\n"
        )
        sys.exit(1)

    is_spec_graph = (kind == "speculative") or (kind == "mixed" and se is True)
    bc = g.get("batch_capacity")
    if "batch_capacity" in g and bc is not None:
        if not is_strict_int(bc) or bc < 1 or bc > REQUEST_LANES:
            sys.stderr.write(f"ERROR: Invalid execution_graphs batch_capacity={bc!r} for kind='{kind}'.\n")
            sys.exit(1)
        if kind == "mixed" and bc < 2:
            sys.stderr.write(f"ERROR: Invalid mixed graph batch_capacity={bc!r} (requires >= 2).\n")
            sys.exit(1)
        if kind in ("scored_prefill", "vision", "audio_encode") and bc != 1:
            sys.stderr.write(f"ERROR: Invalid {kind} graph batch_capacity={bc!r} (requires 1).\n")
            sys.exit(1)
        if prepared_pow2 is not None and bc > prepared_pow2:
            sys.stderr.write(
                f"ERROR: Invalid execution_graphs entry: batch_capacity ({bc}) exceeds prepared request capacity ({prepared_pow2}).\n"
            )
            sys.exit(1)
    tc = g.get("token_capacity")
    if "token_capacity" in g and tc is not None:
        if not is_strict_int(tc) or tc < 1:
            sys.stderr.write(f"ERROR: Invalid execution_graphs token_capacity={tc!r}.\n")
            sys.exit(1)
        if kind in ("decode", "audio_encode", *LIFECYCLE_KINDS) and tc != 1:
            sys.stderr.write(f"ERROR: Invalid {kind} graph geometry: token_capacity must be 1 (got {tc}).\n")
            sys.exit(1)
        if kind == "mixed" and not is_spec_graph and tc != 1:
            sys.stderr.write(f"ERROR: Invalid non-speculative mixed graph geometry: token_capacity must be 1 (got {tc}).\n")
            sys.exit(1)
    pc = g.get("prefill_capacity")
    if "prefill_capacity" in g and pc is not None:
        if not is_strict_int(pc) or pc < 0:
            sys.stderr.write(f"ERROR: Invalid execution_graphs prefill_capacity={pc!r}.\n")
            sys.exit(1)
        if kind != "mixed" and pc != 0:
            sys.stderr.write(
                f"ERROR: Invalid {kind} graph geometry: non-zero prefill_capacity ({pc}; selection.rs:471).\n"
            )
            sys.exit(1)
        if kind == "mixed":
            if pc < 64 or (pc % 64) != 0:
                sys.stderr.write(
                    f"ERROR: Invalid mixed graph geometry: prefill_capacity ({pc}) must be >= 64 and 64-aligned (selection.rs:401).\n"
                )
                sys.exit(1)
            if mdl_prefill_chunk is not None and pc > mdl_prefill_chunk:
                sys.stderr.write(
                    f"ERROR: Invalid mixed graph geometry: prefill_capacity ({pc}) exceeds prefill_chunk_size ({mdl_prefill_chunk}).\n"
                )
                sys.exit(1)

    # Upstream describe.rs:766 emits computed packed_tokens() (protobuf.rs:35-46) & manifest.rs:719-755 validates packed geometry:
    #   mixed                  -> prefill_capacity + (batch_capacity - 1) * token_capacity
    #   decode / lifecycle     -> batch_capacity * token_capacity (raw packed_token_capacity == 0)
    #   prefill/terminal (b=1) -> token_capacity (raw packed_token_capacity == 0)
    #   prefill/terminal (b>=2)-> valid_packed_prefill_geometry (64-aligned, >=64, in [max(b,w), min(b*w, chunk)])
    #   speculative            -> packed_token_capacity in [batch_capacity, batch_capacity * token_capacity]
    raw_ptc = g.get("packed_token_capacity")
    if "packed_token_capacity" in g and raw_ptc is not None:
        if not is_strict_int(raw_ptc) or raw_ptc < 0:
            sys.stderr.write(f"ERROR: Invalid execution_graphs packed_token_capacity={raw_ptc!r}.\n")
            sys.exit(1)
        if kind not in ("speculative", "prefill", "terminal_prefill", "encode") and raw_ptc != 0:
            sys.stderr.write(
                f"ERROR: Invalid {kind} graph geometry: non-zero packed_token_capacity ({raw_ptc}; selection.rs:474-475).\n"
            )
            sys.exit(1)
        if kind in ("prefill", "terminal_prefill") and bc == 1 and raw_ptc != 0:
            sys.stderr.write(
                f"ERROR: Invalid single-request {kind} graph geometry: non-zero packed_token_capacity ({raw_ptc}; selection.rs:407).\n"
            )
            sys.exit(1)
    pt = g.get("packed_tokens") if "packed_tokens" in g else raw_ptc
    if pt is not None:
        if not is_strict_int(pt) or pt < 0:
            sys.stderr.write(f"ERROR: Invalid execution_graphs packed_tokens={pt!r}.\n")
            sys.exit(1)
        if kind == "speculative":
            if bc is not None and tc is not None and not (bc <= pt <= bc * tc):
                sys.stderr.write(
                    f"ERROR: Invalid speculative graph geometry: packed_tokens ({pt}) outside [{bc}, {bc * tc}] "
                    f"(batch_capacity={bc}, token_capacity={tc}; selection.rs:472-473).\n"
                )
                sys.exit(1)
            if tc is not None and tc > 1 and spec_tc is not None and pt > spec_tc:
                sys.stderr.write(
                    f"ERROR: Invalid speculative graph geometry: packed_tokens ({pt}) exceeds speculation.token_capacity ({spec_tc}; selection.rs:488).\n"
                )
                sys.exit(1)
        elif kind in ("decode", *LIFECYCLE_KINDS):
            if bc is not None and tc is not None and pt != bc * tc:
                sys.stderr.write(
                    f"ERROR: Invalid {kind} graph geometry: packed_tokens ({pt}) != batch_capacity * token_capacity ({bc * tc}; protobuf.rs:44).\n"
                )
                sys.exit(1)
        elif kind == "mixed":
            if bc is not None and tc is not None and pc is not None:
                expected_mixed_pt = pc + (bc - 1) * tc
                if pt != expected_mixed_pt:
                    sys.stderr.write(
                        f"ERROR: Invalid mixed graph geometry: packed_tokens ({pt}) != prefill_capacity + (batch_capacity - 1) * token_capacity ({expected_mixed_pt}; protobuf.rs:37-41).\n"
                    )
                    sys.exit(1)
        elif kind in ("prefill", "terminal_prefill"):
            if bc == 1:
                if tc is not None and pt != tc:
                    sys.stderr.write(
                        f"ERROR: Invalid single-request {kind} graph geometry: packed_tokens ({pt}) != token_capacity ({tc}).\n"
                    )
                    sys.exit(1)
            elif bc is not None and bc >= 2 and tc is not None:
                if not (
                    tc <= pt
                    and bc <= pt <= bc * tc
                    and pt >= 64
                    and (pt % 64) == 0
                    and pt <= I32_MAX
                    and (mdl_prefill_chunk is None or pt <= mdl_prefill_chunk)
                ):
                    sys.stderr.write(
                        f"ERROR: Invalid packed {kind} graph geometry: batch={bc}, width={tc}, packed_tokens={pt} "
                        f"(must be 64-aligned >=64 within [max(batch, width), min(batch*width, chunk)]; manifest.rs:719-734).\n"
                    )
                    sys.exit(1)
        elif kind == "encode":
            if bc is not None and tc is not None:
                eff_enc_pt = (bc * tc) if pt == 0 else pt
                if not (tc <= I32_MAX and max(bc, tc) <= eff_enc_pt <= min(bc * tc, I32_MAX)):
                    sys.stderr.write(
                        f"ERROR: Invalid encode graph geometry: batch={bc}, tokens={tc}, packed_tokens={pt} (manifest.rs:739-755).\n"
                    )
                    sys.exit(1)

    dt = g.get("draft_tokens")
    vt = g.get("verify_tokens")
    ds = g.get("draft_source")
    ds_norm = norm_draft_source(ds)
    if is_spec_graph:
        if "verify_tokens" in g:
            if not (is_strict_int(vt) and is_strict_int(tc) and vt == tc):
                sys.stderr.write(
                    f"ERROR: Invalid speculative graph geometry: verify_tokens ({vt!r}) != token_capacity ({tc!r}; selection.rs:481).\n"
                )
                sys.exit(1)
        if "draft_tokens" in g:
            if not (is_strict_int(dt) and dt >= 0):
                sys.stderr.write(
                    f"ERROR: Invalid speculative graph geometry: draft_tokens must be a non-negative integer (got {dt!r}; selection.rs:482).\n"
                )
                sys.exit(1)
            if kind == "speculative" and tc == 1 and dt != 0:
                sys.stderr.write(
                    f"ERROR: Invalid speculative W=1 graph: draft_tokens must be 0 (got {dt!r}; selection.rs:483).\n"
                )
                sys.exit(1)
        if "draft_source" in g and not is_valid_spec_draft_source(ds):
            sys.stderr.write(
                f"ERROR: Invalid speculative graph draft_source={ds!r} (selection.rs:484).\n"
            )
            sys.exit(1)
    else:
        if dt is not None or vt is not None or ("draft_source" in g and ds_norm != 0):
            sys.stderr.write(
                f"ERROR: Non-speculative '{kind}' graph must not carry draft_tokens/verify_tokens/draft_source (selection.rs:486).\n"
            )
            sys.exit(1)

    # Duplicate serving graph variant check (upstream selection.rs:490-493)
    variant_key = (
        kind,
        g.get("sampling_mode"),
        bc,
        tc,
        pc if pc is not None else 0,
        pt,
        dt,
        ds_norm,
        se,
    )
    if variant_key in seen_graph_variants:
        sys.stderr.write(
            f"ERROR: Duplicate serving graph variant in execution_graphs (kind={kind!r}, batch={bc}, tokens={tc}, packed={pt}, drafts={dt}; selection.rs:490).\n"
        )
        sys.exit(1)
    seen_graph_variants.add(variant_key)

    if kind == "decode" and (se is None or se is False):
        found_ordinary = True

    if kind == "speculative" and is_mtp_draft_source(ds) and is_strict_int(tc) and tc > 1 and is_strict_int(dt) and dt > 0:
        all_mtp_depths.append(dt)

if saw_encode and (saw_text or saw_diffusion or saw_vision or saw_text_lifecycle):
    sys.stderr.write("ERROR: Stateless encode graphs cannot be mixed with other graph families (selection.rs:501-505).\n")
    sys.exit(1)
if not saw_text and saw_text_lifecycle:
    sys.stderr.write("ERROR: Text lifecycle graphs require text serving graphs (selection.rs:506-510).\n")
    sys.exit(1)

has_ordinary = found_ordinary
mtp_depth_set = sorted(set(all_mtp_depths))

depths_raw = spec.get("captured_draft_depths")
if isinstance(depths_raw, list):
    summary_depths = []
    for d in depths_raw:
        if isinstance(d, dict) and is_strict_int(d.get("draft_tokens")) and d["draft_tokens"] > 0:
            summary_depths.append(d["draft_tokens"])
    unbacked = sorted(set(summary_depths) - set(mtp_depth_set))
    if unbacked:
        sys.stderr.write(
            f"ERROR: Speculation summary captured_draft_depths claims depths {unbacked} not backed by any MTP speculative graph "
            f"in execution_graphs (verified MTP depths: {mtp_depth_set}).\n"
        )
        sys.exit(1)

max_captured_drafts = max(mtp_depth_set) if mtp_depth_set else 0

# Exact upstream selection.rs:277-315 draft depth, adaptive/fixed verification, and eligible_widths validation.
eff_drafts = req_drafts if req_drafts is not None else max_captured_drafts
if req_drafts is not None:
    if req_drafts == 0:
        if has_ordinary is not True:
            sys.stderr.write(
                "ERROR: Requested draft tokens = 0, but ordinary W=1 (non-speculative) decode graphs are not confirmed "
                "for this core (MTP-only). Re-export with draft tokens = 0 or FLARE_INCLUDE_NO_MTP=1.\n"
            )
            sys.exit(1)
    elif req_drafts > max_captured_drafts:
        sys.stderr.write(
            f"ERROR: Requested draft tokens ({req_drafts}) exceeds this core's captured maximum ({max_captured_drafts}).\n"
        )
        sys.exit(1)

if adaptive_mode in ("1", "on", "0", "off") and (max_captured_drafts == 0 or (eff_widths is not None and not eff_widths)):
    sys.stderr.write(
        f"ERROR: FLARE_MTP_ADAPTIVE_VERIFICATION={adaptive_mode} requires a core captured with speculation (this core has draft tokens = 0).\n"
    )
    sys.exit(1)

eligible_widths = set()
eligible_depths = set()
for g in exec_graphs:
    if not isinstance(g, dict) or g.get("kind") != "speculative" or not is_mtp_draft_source(g.get("draft_source")):
        continue
    bc = g.get("batch_capacity")
    tc = g.get("token_capacity")
    dt = g.get("draft_tokens")
    pt = g.get("packed_tokens") if "packed_tokens" in g else g.get("packed_token_capacity")
    if not (is_strict_int(tc) and is_strict_int(dt) and dt <= eff_drafts):
        continue
    if spec_max_batch is not None and bc is not None and bc > spec_max_batch:
        continue
    if eff_widths_set is not None and tc not in eff_widths_set:
        continue
    if tc > 1 and spec_tc is not None and pt is not None and pt > spec_tc:
        continue
    eligible_widths.add(tc)
    if tc > 1 and dt > 0:
        eligible_depths.add(dt)

if adaptive_mode in ("1", "on"):
    eff_adaptive = True
elif adaptive_mode in ("0", "off"):
    eff_adaptive = False
else:
    eff_adaptive = (captured_fixed is None)

if eff_adaptive or eff_drafts == 0 or (eff_widths is not None and len(eff_widths) == 0):
    eff_fixed = None
elif captured_fixed is not None:
    eff_fixed = captured_fixed
else:
    wider = [w for w in eligible_widths if w > 1]
    if not wider:
        sys.stderr.write(
            f"ERROR: No captured speculative width fits requested draft depth ({eff_drafts}) in non-adaptive mode (selection.rs:303).\n"
        )
        sys.exit(1)
    eff_fixed = max(wider)

spec_enabled = (eff_drafts > 0) and (eff_fixed != 1) and (eff_widths is None or len(eff_widths) > 0)
if spec_enabled:
    if (not eligible_widths) or all(w == 1 for w in eligible_widths) or (eff_fixed is not None and eff_fixed not in eligible_widths):
        sys.stderr.write(
            f"ERROR: No eligible captured speculative width fits requested draft depth ({eff_drafts}) and fixed width ({eff_fixed}); "
            f"eligible widths={sorted(eligible_widths)}, captured widths={eff_widths} (selection.rs:307-309).\n"
        )
        sys.exit(1)
    eff_model = manifest.get("model") or model_hint
    if req_drafts is not None and eff_model == "glimmer" and req_drafts not in eligible_depths:
        sys.stderr.write(
            f"ERROR: Requested Glimmer draft tokens ({req_drafts}) is not eligible in this core "
            f"(eligible draft depths: {sorted(eligible_depths)}; Glimmer exports capture only {{0, k}}).\n"
        )
        sys.exit(1)

selected_tc = spec_tc

# Exact upstream serving-policy graph filtering & per-batch lifecycle/speculative coverage (selection.rs:536-629,735-805).
if eff_active is not None:
    text_kind = "speculative" if spec_enabled else "decode"
    tbcs = [
        g["batch_capacity"]
        for g in exec_graphs
        if g.get("kind") == text_kind
        and (not spec_enabled or is_mtp_draft_source(g.get("draft_source")))
        and is_strict_int(g.get("batch_capacity"))
        and g["batch_capacity"] >= eff_active
    ]
    text_max_batch = min(tbcs) if tbcs else eff_active
else:
    text_max_batch = None

retained_graphs = []
for g in exec_graphs:
    kind = g.get("kind")
    se = g.get("speculation_enabled")
    bc = g.get("batch_capacity")
    tc = g.get("token_capacity")
    dt = g.get("draft_tokens")
    ds = g.get("draft_source")
    pt = g.get("packed_tokens") if "packed_tokens" in g else g.get("packed_token_capacity")
    # within_batch_limit (selection.rs:774-797)
    if text_max_batch is not None and bc is not None and kind not in DIFFUSION_KINDS and kind != "encode":
        if kind == "vision":
            if bc != 1:
                continue
        else:
            needs_multiple = (kind == "mixed") or (bc >= 2 and kind in ("prefill", "terminal_prefill"))
            if bc > text_max_batch or (eff_active is not None and eff_active < 2 and needs_multiple):
                continue
    if kind not in DIFFUSION_KINDS and kind != "encode" and se is not None and se != spec_enabled:
        continue
    if kind == "decode" and spec_enabled:
        continue
    if kind == "speculative" or (kind == "mixed" and spec_enabled):
        if not (
            spec_enabled
            and is_mtp_draft_source(ds)
            and is_strict_int(dt)
            and dt <= eff_drafts
            and (eff_widths_set is None or tc in eff_widths_set)
            and (tc == 1 or eff_fixed is None or tc == eff_fixed)
        ):
            continue
    if kind == "speculative" and is_strict_int(tc) and tc > 1:
        if selected_tc is not None and pt is not None and pt > selected_tc:
            continue
    retained_graphs.append(g)

# Family retention, lifecycle & per-batch generation geometry coverage (selection.rs:568-629).
if not saw_diffusion and not saw_encode and not saw_text:
    sys.stderr.write("ERROR: rank 0 lacks serving graphs within selected geometry (selection.rs:568-572).\n")
    sys.exit(1)
if saw_encode and not any(g.get("kind") == "encode" for g in retained_graphs):
    sys.stderr.write("ERROR: rank 0 lacks encode graph within selected geometry (selection.rs:573-577).\n")
    sys.exit(1)
if saw_diffusion:
    for req_dk in DIFFUSION_KINDS:
        if not any(g.get("kind") == req_dk for g in retained_graphs):
            sys.stderr.write(
                f"ERROR: rank 0 lacks {req_dk} graph within selected diffusion geometry (selection.rs:578-586).\n"
            )
            sys.exit(1)
if saw_vision and not any(g.get("kind") == "vision" for g in retained_graphs):
    sys.stderr.write("ERROR: rank 0 lacks vision graph within selected geometry (selection.rs:587-591).\n")
    sys.exit(1)

gen_kind = "speculative" if spec_enabled else "decode"
lifecycle_batches = set()
if saw_text:
    for req_k in (*LIFECYCLE_KINDS, gen_kind):
        if not any(
            g.get("kind") == req_k and (req_k != "speculative" or g.get("token_capacity") == 1)
            for g in retained_graphs
        ):
            sys.stderr.write(
                f"ERROR: rank 0 lacks {req_k} graph within selected generation geometry (selection.rs:593-598).\n"
            )
            sys.exit(1)
    lifecycle_batches = {
        g["batch_capacity"]
        for g in retained_graphs
        if g.get("kind") in LIFECYCLE_KINDS and is_strict_int(g.get("batch_capacity"))
    }
    for batch in sorted(lifecycle_batches):
        for req_k in (*LIFECYCLE_KINDS, gen_kind):
            if not any(
                g.get("kind") == req_k
                and g.get("batch_capacity") == batch
                and (req_k != "speculative" or g.get("token_capacity") == 1)
                for g in retained_graphs
            ):
                sys.stderr.write(
                    f"ERROR: rank 0 lacks {req_k} graph for batch {batch} within selected generation geometry (selection.rs:605-613).\n"
                )
                sys.exit(1)

if spec_enabled:
    speculative_batches = set(lifecycle_batches) | {
        g["batch_capacity"]
        for g in retained_graphs
        if g.get("kind") == "speculative"
        and g.get("token_capacity") == 1
        and is_strict_int(g.get("batch_capacity"))
    }
    for batch in sorted(speculative_batches):
        if (selected_tc is None or batch * 2 <= selected_tc) and not any(
            g.get("kind") == "speculative"
            and g.get("batch_capacity") == batch
            and is_strict_int(g.get("token_capacity"))
            and g["token_capacity"] > 1
            for g in retained_graphs
        ):
            sys.stderr.write(
                f"ERROR: rank 0 lacks speculative graph for batch {batch} within selected generation geometry "
                f"(fixed_width={eff_fixed}, token_capacity={selected_tc}; selection.rs:614-628).\n"
            )
            sys.exit(1)

# 3. CPU & GPU lossless KV codec compatibility check (exact upstream deployment_select.rs:860-883; strictly fail-closed)
if kv_codec in ("cpu", "gpu"):
    has_codec_layout = None
    has_gpu_codec = None
    if isinstance(inspect_data.get("contract"), dict):
        mc = inspect_data["contract"].get("model_contract")
        if isinstance(mc, dict) and isinstance(mc.get("cache"), dict):
            cache = mc["cache"]
            cl = cache.get("codec_layout")
            if isinstance(cl, dict) and bool(cl):
                has_codec_layout = True
                gm = cl.get("gpu_module")
                has_gpu_codec = isinstance(gm, str) and bool(gm.strip())
            elif "codec_layout" in cache or cache:
                has_codec_layout = False
                has_gpu_codec = False
    if "--no-gpu-kv-codec" in rep_args:
        has_gpu_codec = False
    for p in params:
        if not isinstance(p, dict):
            continue
        k = str(p.get("key") or p.get("name") or "").lower()
        v = p.get("value")
        if k == "no_gpu_kv_codec" and v in (True, "true", "1", 1):
            has_gpu_codec = False
        elif k == "gpu_kv_codec" and v in (False, "false", "0", 0):
            has_gpu_codec = False
        elif k == "gpu_kv_codec" and v in (True, "true", "1", 1) and has_gpu_codec is None:
            has_gpu_codec = True
    if manifest.get("no_gpu_kv_codec") is True:
        if has_gpu_codec is True:
            sys.stderr.write(
                "ERROR: Local manifest declares no_gpu_kv_codec=true, contradicting inspected GPU KV codec metadata.\n"
            )
            sys.exit(1)
        has_gpu_codec = False

    if has_codec_layout is False:
        sys.stderr.write(
            f"ERROR: Core was exported without a checkpoint codec_layout; cannot enable FLARE_LOSSLESS_KV_COMPRESSION={kv_codec}.\n"
        )
        sys.exit(1)
    if has_codec_layout is None:
        sys.stderr.write(
            f"ERROR: Cannot verify checkpoint codec_layout for this core (missing contract.model_contract.cache.codec_layout); "
            f"refusing to enable FLARE_LOSSLESS_KV_COMPRESSION={kv_codec} before stopping running services.\n"
        )
        sys.exit(1)
    if kv_codec == "gpu":
        if has_gpu_codec is False:
            sys.stderr.write(
                "ERROR: FLARE_LOSSLESS_KV_COMPRESSION=gpu cannot be used with a core exported with --no-gpu-kv-codec "
                "(or without an embedded GPU KV codec module). Re-export with FLARE_NO_GPU_KV_CODEC=0 or use FLARE_LOSSLESS_KV_COMPRESSION=off|cpu.\n"
            )
            sys.exit(1)
        if has_gpu_codec is None:
            sys.stderr.write(
                "ERROR: Cannot verify embedded GPU KV codec module for this core; "
                "refusing to enable FLARE_LOSSLESS_KV_COMPRESSION=gpu before stopping running services.\n"
            )
            sys.exit(1)

# Emit inspected core signer metadata (fingerprint\tnamespace) for publisher profile matching.
core_meta = inspect_data.get("core") if isinstance(inspect_data.get("core"), dict) else {}
pub_meta = core_meta.get("publisher") if isinstance(core_meta.get("publisher"), dict) else {}
sig_fp = str(pub_meta.get("fingerprint") or "").strip().lower()
sig_ns = str(pub_meta.get("namespace") or "").strip()
print(f"{sig_fp}\t{sig_ns}")
PY
)" || return 1
  IFS=$'\t' read -r VALIDATED_SIGNER_FP VALIDATED_SIGNER_NS <<< "$signer_meta"
  return 0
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
  if ! _uint_in_range "$k" 0 7; then
    echo "ERROR: Invalid Nano draft token count '$k' (expected canonical integer 0..7)." >&2
    return 1
  fi
  printf '%s' "$k"
}

_glimmer_export_draft_tokens() {
  local k="$GLIMMER_FLARE_DRAFT_TOKENS"
  if ! _uint_in_range "$k" 0 15; then
    echo "ERROR: Invalid GLIMMER_FLARE_DRAFT_TOKENS='$k' (expected canonical integer 0..15)." >&2
    return 1
  fi
  printf '%s' "$k"
}

# Parent-shell capability resolution (NEVER called inside command substitutions so probes run at most once
# and export args + manifest + hash always observe the exact same resolved values).
# Sets: FLARE_IGN_TOP_HELP, FLARE_IGN_NANO_HELP, FLARE_EFF_NO_GPU_KV_CODEC, FLARE_EFF_NANO_LM_HEAD, FLARE_EFF_NANO_EXPERT_SCALE.
FLARE_IGN_TOP_HELP=""
FLARE_IGN_TOP_PROBED=0
FLARE_IGN_NANO_HELP=""
FLARE_IGN_NANO_PROBED=0
FLARE_EFF_NO_GPU_KV_CODEC=""
FLARE_EFF_NANO_LM_HEAD=""
FLARE_EFF_NANO_EXPERT_SCALE=""

_flare_probe_ignition_top_help() {
  local require_ok="${1:-0}"
  if (( FLARE_IGN_TOP_PROBED == 1 )); then
    return 0
  fi
  local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
  if [[ ! -x "$ign" ]]; then
    if (( require_ok == 1 )); then
      echo "ERROR: ignition CLI not found at $ign." >&2
      return 1
    fi
    return 0
  fi
  local rc=0
  FLARE_IGN_TOP_HELP="$("$ign" export --help 2>&1)" || rc=$?
  if (( rc != 0 )); then
    echo "ERROR: Failed to probe '$ign export --help' (exit ${rc}): ${FLARE_IGN_TOP_HELP:0:200}" >&2
    return 1
  fi
  FLARE_IGN_TOP_PROBED=1
  return 0
}

_flare_probe_ignition_nano_help() {
  local require_ok="${1:-0}"
  if (( FLARE_IGN_NANO_PROBED == 1 )); then
    return 0
  fi
  local ign="$FLARE_ROOT/recipes/.venv/bin/ignition"
  if [[ ! -x "$ign" ]]; then
    if (( require_ok == 1 )); then
      echo "ERROR: ignition CLI not found at $ign." >&2
      return 1
    fi
    return 0
  fi
  local rc=0
  FLARE_IGN_NANO_HELP="$("$ign" export nemochonk-nano --help 2>&1)" || rc=$?
  if (( rc != 0 )); then
    echo "ERROR: Failed to probe '$ign export nemochonk-nano --help' (exit ${rc}): ${FLARE_IGN_NANO_HELP:0:200}" >&2
    return 1
  fi
  FLARE_IGN_NANO_PROBED=1
  return 0
}

_flare_init_ignition_caps() {
  local model="$1" require_ok="${2:-0}"
  case "$FLARE_NO_GPU_KV_CODEC" in
    1|on)  FLARE_EFF_NO_GPU_KV_CODEC="1" ;;
    0|off) FLARE_EFF_NO_GPU_KV_CODEC="0" ;;
    auto)
      _flare_probe_ignition_top_help "$require_ok" || return 1
      if (( FLARE_IGN_TOP_PROBED == 1 )); then
        if grep -Fq -- "--no-gpu-kv-codec" <<< "$FLARE_IGN_TOP_HELP"; then
          FLARE_EFF_NO_GPU_KV_CODEC="1"
        else
          FLARE_EFF_NO_GPU_KV_CODEC="0"
        fi
      else
        FLARE_EFF_NO_GPU_KV_CODEC="auto"
      fi
      ;;
    *)
      echo "ERROR: Unknown FLARE_NO_GPU_KV_CODEC='$FLARE_NO_GPU_KV_CODEC' (expected auto, 1/on, or 0/off)." >&2
      return 1
      ;;
  esac

  if [[ "$model" == "nano" ]]; then
    case "$FLARE_LM_HEAD_QUANT" in
      bf12) FLARE_EFF_NANO_LM_HEAD="bf12" ;;
      off)  FLARE_EFF_NANO_LM_HEAD="bf16" ;;
      auto)
        _flare_probe_ignition_nano_help "$require_ok" || return 1
        if (( FLARE_IGN_NANO_PROBED == 1 )); then
          if grep -Fq -- "--lm-head-quantization" <<< "$FLARE_IGN_NANO_HELP"; then
            FLARE_EFF_NANO_LM_HEAD="bf12"
          else
            FLARE_EFF_NANO_LM_HEAD="bf16"
          fi
        else
          FLARE_EFF_NANO_LM_HEAD="auto"
        fi
        ;;
      *)
        echo "ERROR: Unknown FLARE_LM_HEAD_QUANT='$FLARE_LM_HEAD_QUANT' (expected auto, bf12, or off)." >&2
        return 1
        ;;
    esac

    if [[ -n "$NANO_MOE_W2_COMPACT" ]]; then
      FLARE_EFF_NANO_EXPERT_SCALE="w2-${NANO_MOE_W2_COMPACT}"
    else
      case "$FLARE_EXPERT_SCALE_COMPRESSION" in
        csf|native) FLARE_EFF_NANO_EXPERT_SCALE="$FLARE_EXPERT_SCALE_COMPRESSION" ;;
        off)        FLARE_EFF_NANO_EXPERT_SCALE="native" ;;
        auto)
          _flare_probe_ignition_nano_help "$require_ok" || return 1
          if (( FLARE_IGN_NANO_PROBED == 1 )); then
            if grep -Fq -- "--expert-scale-compression" <<< "$FLARE_IGN_NANO_HELP"; then
              FLARE_EFF_NANO_EXPERT_SCALE="csf"
            else
              FLARE_EFF_NANO_EXPERT_SCALE="native"
            fi
          else
            FLARE_EFF_NANO_EXPERT_SCALE="auto"
          fi
          ;;
        *)
          echo "ERROR: Unknown FLARE_EXPERT_SCALE_COMPRESSION='$FLARE_EXPERT_SCALE_COMPRESSION' (expected auto, csf, native, or off)." >&2
          return 1
          ;;
      esac
    fi
  fi
  return 0
}

# Validate and serialize all kernel-affecting allowlisted B12X_* export env vars into compact sorted JSON.
# Note: B12X_COMPILE_WORKERS does not affect generated kernels and is excluded so compile parallelism never splits hashes.
# Note: B12X_TURBO_ATTN=0 is excluded from the manifest dict (matching baseline unset behavior) while still forwarded on export.
_collect_b12x_manifest_json() {
  local pairs=()
  local name raw norm
  for name in \
    B12X_SM120_CONSUMER_PDL \
    B12X_SM120_DSMEM_SPLIT \
    B12X_TC_GEMV_DSMEM_SPLIT \
    B12X_NVFP4_TC_GEMV_PDL \
    B12X_MXFP8_TC_GEMV_PDL \
    B12X_WO_TC_GEMV_PDL \
    B12X_BF16_GEMV_PDL \
    B12X_DSA_INDEXER_PDL \
    B12X_WARP_HIST_TOPK_PDL \
    B12X_PREFILL_128X256_PDL \
    B12X_SITU_MOE_PDL \
    B12X_SPEC_FUSE_PDL \
    B12X_FUSED_FP8_PREFILL \
    B12X_DENSE_ATOM_24; do
    raw="${!name:-}"
    if [[ -n "$raw" ]]; then
      norm="$(_norm_b12x_bool "$raw" "$name")" || return 1
      pairs+=("${name}=${norm}")
    fi
  done
  for name in \
    B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES \
    B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES; do
    raw="${!name:-}"
    if [[ -n "$raw" ]]; then
      if ! _uint_in_range "$raw" 1 1048576; then
        echo "ERROR: Invalid ${name}='${raw}' (expected canonical integer 1..1048576)." >&2
        return 1
      fi
      pairs+=("${name}=${raw}")
    fi
  done
  if [[ -n "${B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES:-}" && -n "${B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES:-}" ]] && \
     (( B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES > B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES )); then
    echo "ERROR: B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES (${B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES}) must be <= B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES (${B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES})." >&2
    return 1
  fi
  if [[ -n "$B12X_TURBO_ATTN" && "$B12X_TURBO_ATTN" != "0" && "$B12X_TURBO_ATTN" != "1" ]]; then
    echo "ERROR: Invalid B12X_TURBO_ATTN='$B12X_TURBO_ATTN' (expected empty, 0, or 1)." >&2
    return 1
  fi
  if [[ "$B12X_TURBO_ATTN" == "1" ]]; then
    pairs+=("B12X_TURBO_ATTN=1")
  fi
  python3 -c '
import json, sys
out = {}
for item in sys.argv[1:]:
    k, v = item.split("=", 1)
    out[k] = v
print(json.dumps(out, sort_keys=True, separators=(",", ":")))
' ${pairs[@]+"${pairs[@]}"}
}

# Build canonical JSON manifest of all export-affecting inputs using parent-shell resolved capabilities.
# Optional fields (no_stream_overlap, b12x_env, mtp_overlay, export_no_adaptive_verification) are omitted when at
# their default-off values so baseline records stay 100% byte-identical across PR layers with zero re-exports.
_flare_core_manifest_json() {
  local model="$1"
  local eff_no_gpu_kv="$FLARE_EFF_NO_GPU_KV_CODEC"
  if [[ -z "$eff_no_gpu_kv" ]]; then
    echo "ERROR: _flare_init_ignition_caps must be called before _flare_core_manifest_json." >&2
    return 1
  fi
  case "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" in
    0|1) ;;
    *)
      echo "ERROR: Invalid FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION='$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION' (expected 0 or 1)." >&2
      return 1
      ;;
  esac
  local b12x_json
  b12x_json="$(_collect_b12x_manifest_json)" || return 1
  if [[ "$model" == "nano" ]]; then
    local nano_k eff_lmh eff_esc eff_dhead chunk overlay_abs=""
    nano_k="$(_nano_export_draft_tokens)" || return 1
    eff_lmh="$FLARE_EFF_NANO_LM_HEAD"
    eff_esc="$FLARE_EFF_NANO_EXPERT_SCALE"
    if (( nano_k == 0 )); then
      eff_dhead="none"
    else
      eff_dhead="${DRAFT_HEAD_QUANT:-none}"
    fi
    if [[ -n "$NANO_MTP_OVERLAY" ]]; then
      if [[ -z "${NANO_MTP_OVERLAY//[[:space:]]/}" ]]; then
        echo "ERROR: Invalid NANO_MTP_OVERLAY='$NANO_MTP_OVERLAY' (must not be whitespace-only)." >&2
        return 1
      fi
      overlay_abs="$(_abs_path "$NANO_MTP_OVERLAY")"
    fi
    chunk="${FLARE_PREFILL_CHUNK_SIZE:-4096}"
    python3 - \
      "$NANO_HF_REPO" "$NANO_HF_REVISION" "$NANO_MODEL_DIR" \
      "$FLARE_MODE" "$nano_k" "$eff_dhead" "$eff_lmh" "$eff_esc" \
      "$NANO_MOE_W2_COMPACT" "$NANO_DENSE_QUANT" "$NANO_PACKED_PREFILL" "$NANO_MIXED_PREFILL" "$NANO_MTP_LOCAL_WINDOW" "$NANO_NO_STREAM_OVERLAP" \
      "$FLARE_MAX_CONCURRENCY" "$FLARE_IMAGE_CONCURRENCY" "$chunk" "$FLARE_SPEC_TOKEN_CAPACITY" "$FLARE_INCLUDE_NO_MTP" \
      "$FLARE_AUTOTUNE_EFFORT" "$FLARE_LOCK_GPU_CLOCKS" "$eff_no_gpu_kv" \
      "$b12x_json" "$B12X_TURBO_ATTN" "$overlay_abs" "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" <<'PY'
import json, sys
(hf_repo, hf_rev, model_dir, mode, k, dhead, lmh, esc,
 w2c, dense, packed, mixed, mtpw, noso, max_c, img_c, chunk, cap, inc_nomtp,
 autotune, lock_clk, no_gpu_kv, b12x_json, turbo, overlay_abs, exp_no_adapt) = sys.argv[1:]
k_i = int(k)
turbo_on = (turbo == "1")
b12x_env = json.loads(b12x_json)
lossless_target = (mode == "OPT1" and dense == "" and w2c in ("", "e4m1") and not turbo_on)
obj = {
    "schema": 2,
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
    "mtp_local_window": int(mtpw) if (k_i > 0 and mtpw.isdigit()) else None,
    "language_model_only": False,
    "max_concurrency": int(max_c),
    "image_concurrency": int(img_c),
    "prefill_chunk_size": int(chunk),
    "spec_token_capacity": int(cap) if k_i > 0 else None,
    "include_no_mtp": (inc_nomtp == "1") if k_i > 0 else False,
    "autotune_effort": autotune,
    "lock_gpu_clocks": lock_clk == "1",
    "no_gpu_kv_codec": (True if no_gpu_kv == "1" else (False if no_gpu_kv == "0" else "auto")),
    "lossless_target": lossless_target,
    "lossless_kv": True,
}
if noso == "1":
    obj["no_stream_overlap"] = True
if k_i > 0 and overlay_abs:
    obj["mtp_overlay"] = overlay_abs
if k_i > 0 and exp_no_adapt == "1":
    obj["export_no_adaptive_verification"] = True
if b12x_env:
    obj["b12x_env"] = b12x_env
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
      "$b12x_json" "$B12X_TURBO_ATTN" "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" <<'PY'
import json, sys
(hf_repo, hf_rev, model_dir, kv_dtype, k, asst_repo, asst_rev, asst_dir,
 dhead, dbody, gbudget, text_only, max_c, img_c, chunk, cap, inc_nomtp,
 autotune, lock_clk, no_gpu_kv, b12x_json, turbo, exp_no_adapt) = sys.argv[1:]
k_i = int(k)
is_text = text_only == "1"
turbo_on = (turbo == "1")
b12x_env = json.loads(b12x_json)
obj = {
    "schema": 2,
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
    "spec_token_capacity": int(cap) if k_i > 0 else None,
    "include_no_mtp": (inc_nomtp == "1") if k_i > 0 else False,
    "autotune_effort": autotune,
    "lock_gpu_clocks": lock_clk == "1",
    "no_gpu_kv_codec": (True if no_gpu_kv == "1" else (False if no_gpu_kv == "0" else "auto")),
    "lossless_target": not turbo_on,
    "lossless_kv": kv_dtype == "bf16",
}
if k_i > 0 and exp_no_adapt == "1":
    obj["export_no_adaptive_verification"] = True
if b12x_env:
    obj["b12x_env"] = b12x_env
print(json.dumps(obj, sort_keys=True, separators=(",", ":")))
PY
  else
    echo "ERROR: _flare_core_manifest_json expected nano or glimmer, got '$model'." >&2
    return 1
  fi
}

_flare_record_key_from_manifest() {
  local model="$1" manifest_json="$2"
  local h prefix
  h="$(_short_hash "$manifest_json" 10)"
  if [[ "$model" == "nano" ]]; then
    prefix="nano-${FLARE_MODE}"
  else
    prefix="glimmer-${GLIMMER_KV_DTYPE}"
  fi
  printf '%s-%s' "$prefix" "$h"
}

_flare_core_record_key_for() {
  local model="$1"
  _flare_init_ignition_caps "$model" 0 || return 1
  local manifest_json
  manifest_json="$(_flare_core_manifest_json "$model")" || return 1
  _flare_record_key_from_manifest "$model" "$manifest_json"
}

# Resolve an explicit record key (e.g. nano-OPT1-a1b2c3d4e5) or canonical computed key.
# Never falls back automatically to unverifiable legacy records (legacy records require explicit selection).
# Sets RESOLVED_RECORD_KEY, RESOLVED_CORE_PATH, RESOLVED_MANIFEST_PATH, RESOLVED_MTP_PATH, RESOLVED_CONC_PATH, RESOLVED_LEGACY_HINT.
_flare_resolve_record_files() {
  local model="$1" explicit_rec="${2:-}"
  RESOLVED_RECORD_KEY=""
  RESOLVED_CORE_PATH=""
  RESOLVED_MANIFEST_PATH=""
  RESOLVED_MTP_PATH=""
  RESOLVED_CONC_PATH=""
  RESOLVED_LEGACY_HINT=""

  if [[ -n "$explicit_rec" ]]; then
    local key="$explicit_rec"
    if [[ "$key" == */* ]]; then
      key="$(basename "$key")"
    fi
    key="${key%.manifest.json}"
    key="${key%.path}"
    key="${key#core-}"
    if [[ -z "$key" || ! "$key" =~ ^[A-Za-z0-9._-]+$ ]]; then
      echo "ERROR: Invalid explicit core record selector '$explicit_rec'." >&2
      return 1
    fi
    if [[ "$model" == "nano" && "$key" == glimmer-* ]] || [[ "$model" == "glimmer" && "$key" == nano-* ]]; then
      echo "ERROR: Explicit core record '$key' belongs to the other model, not MODEL=$model." >&2
      return 1
    fi
    RESOLVED_RECORD_KEY="$key"
    RESOLVED_MANIFEST_PATH="$FLARE_ROOT/core-${key}.manifest.json"
    RESOLVED_MTP_PATH="$FLARE_ROOT/core-${key}.mtp"
    RESOLVED_CONC_PATH="$FLARE_ROOT/core-${key}.concurrency"
    if [[ -f "$RESOLVED_MANIFEST_PATH" ]]; then
      local mf_model
      mf_model="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("model") or "")' "$RESOLVED_MANIFEST_PATH" 2>/dev/null || true)"
      if [[ -n "$mf_model" && "$mf_model" != "$model" ]]; then
        echo "ERROR: Explicit core record '$key' manifest specifies model='$mf_model', not MODEL=$model." >&2
        return 1
      fi
    fi
    if [[ -f "$FLARE_ROOT/core-${key}.path" ]]; then
      local p
      p="$(head -n 1 "$FLARE_ROOT/core-${key}.path" | tr -d '\r\n')"
      if [[ -n "$p" ]]; then
        p="$(_abs_path "$p")"
        if [[ -f "$p" ]]; then
          RESOLVED_CORE_PATH="$p"
        fi
      fi
    fi
    return 0
  fi

  _flare_init_ignition_caps "$model" 0 || return 1
  local manifest_json key
  manifest_json="$(_flare_core_manifest_json "$model")" || return 1
  key="$(_flare_record_key_from_manifest "$model" "$manifest_json")"
  RESOLVED_RECORD_KEY="$key"
  RESOLVED_MANIFEST_PATH="$FLARE_ROOT/core-${key}.manifest.json"
  RESOLVED_MTP_PATH="$FLARE_ROOT/core-${key}.mtp"
  RESOLVED_CONC_PATH="$FLARE_ROOT/core-${key}.concurrency"
  if [[ -f "$FLARE_ROOT/core-${key}.path" ]]; then
    local p
    p="$(head -n 1 "$FLARE_ROOT/core-${key}.path" | tr -d '\r\n')"
    if [[ -n "$p" ]]; then
      p="$(_abs_path "$p")"
      if [[ -f "$p" ]]; then
        RESOLVED_CORE_PATH="$p"
        return 0
      fi
    fi
  fi

  # Do NOT silently fall back to unverifiable pre-manifest legacy records; report a helpful hint if one exists.
  local cand
  if [[ "$model" == "nano" ]]; then
    cand="nano-${FLARE_MODE}"
  else
    cand="glimmer-${GLIMMER_KV_DTYPE}"
  fi
  if [[ -f "$FLARE_ROOT/core-${cand}.path" ]]; then
    RESOLVED_LEGACY_HINT="$cand"
  fi
  return 0
}

# Optional llama-swap on-demand model auto-swapper (wraps exported HyperFlare cores on :8000/v1)
LLAMA_SWAP_SERVICE="${LLAMA_SWAP_SERVICE:-spark-llama-swap}"
LLAMA_SWAP_VERSION="${LLAMA_SWAP_VERSION:-}"
LLAMA_SWAP_START_PORT="${LLAMA_SWAP_START_PORT:-10001}"
LLAMA_SWAP_TTL="${LLAMA_SWAP_TTL:-0}"
LLAMA_SWAP_PRELOAD="${LLAMA_SWAP_PRELOAD:-nano}"
# Per-model llama-swap concurrency limit override (empty = auto max(10, eff_conc), preventing silent HTTP 429 at C>10).
LLAMA_SWAP_CONCURRENCY_LIMIT="${LLAMA_SWAP_CONCURRENCY_LIMIT:-}"
# 0 = disable llama-swap's background `nvidia-smi --loop 5` polling (which polls [N/A] fields on GB10 UMA); 1 = enable.
LLAMA_SWAP_PERF_MONITOR="${LLAMA_SWAP_PERF_MONITOR:-0}"
# MB of zstd+CBOR request/response capture buffer kept in llama-swap RAM (0 = off; upstream default is 5 MB).
LLAMA_SWAP_CAPTURE_BUFFER="${LLAMA_SWAP_CAPTURE_BUFFER:-0}"
# 0 = do not inject synthetic loading-status reasoning SSE chunks (preserves accurate cold-swap TTFT & strict API clients); 1 = enable.
LLAMA_SWAP_SEND_LOADING_STATE="${LLAMA_SWAP_SEND_LOADING_STATE:-0}"
# Graceful unload timeout seconds (empty = 30s, or auto-bumped when FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN is configured).
LLAMA_SWAP_UNLOAD_TIMEOUT="${LLAMA_SWAP_UNLOAD_TIMEOUT:-}"
