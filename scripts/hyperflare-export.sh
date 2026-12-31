#!/usr/bin/env bash
# Export MODEL=nano (default) or MODEL=glimmer to a native HyperFlare core
# using official upstream local-inference-lab/hyperflare-recipes (main).
#
# For MODEL=nano (FLARE_MODE):
#   OPT1  (default): 100% lossless target (native MXFP4/MXFP8/BF16, MTP k=5 [0..7], NVFP4 draft head, auto bit-exact BF12 lm_head)
#   OPT2a          : 8-bit MXFP8 GDP (LOSSY GDP) + bit-exact BF12 lm_head (or BF16 with FLARE_LM_HEAD_QUANT=off), MTP k=3
#   OPT3           : 8-bit MXFP8 GDP (LOSSY GDP) + bit-exact BF12 lm_head (or BF16 with FLARE_LM_HEAD_QUANT=off), MTP k=7
# After updating recipes, re-export / re-prepare this Mistral 5 core to pick up merged kernel changes (#746/flashinfer#786, flashinfer#847, #630, #810).
# Optional 100% lossless flag: NANO_MOE_W2_COMPACT=e4m1 / --moe-w2-compact e4m1 (#746/flashinfer#786, 6-bit bit-exact).
# Optional LOSSY flag (not default): NANO_DENSE_QUANT=mxfp8 / --dense-quantization mxfp8 (#812).
# Optional: FLARE_PREFILL_CHUNK_SIZE=<multiple of 64; >=3136 on Nano>, FLARE_LANGUAGE_MODEL_ONLY=1 (Glimmer only).
#
# For MODEL=glimmer (GLIMMER_KV_DTYPE=bf16|fp8; default bf16 = lossless KV matching checkpoint kv_cache_quant_algo=null):
#   Official #588 muse_glimmer recipe: QAT ModelOpt NVFP4 + 50L Vision + 5-layer DFlash-2 (default 11 drafts, max 15)
#   Optional draft-only flag (not default; verified output stays lossless):
#     GLIMMER_DRAFT_BODY_QUANT=nvfp4 (#807, works with NVFP4-assistant or BF16 meta-models/Muse-Glimmer-1.5-30B-assistant)
#   Note: GLIMMER_DRAFT_HEAD_QUANT=nvfp4 (#805) is only for FP8/BF16-lm_head checkpoints (satellitedown/Meta NVFP4 lm_head is already W4A16_NVFP4).
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ "$MODEL" == "all" ]]; then
  echo "ERROR: Export one model at a time: MODEL=nano ./scripts/hyperflare-export.sh  or  MODEL=glimmer ./scripts/hyperflare-export.sh" >&2
  exit 1
fi

case "$FLARE_AUTOTUNE_EFFORT" in
  off|default|audit) ;;
  *)
    echo "ERROR: Unknown FLARE_AUTOTUNE_EFFORT='$FLARE_AUTOTUNE_EFFORT' (expected off, default, or audit)." >&2
    exit 1
    ;;
esac

case "$FLARE_LANGUAGE_MODEL_ONLY" in
  0|1) ;;
  *)
    echo "ERROR: Unknown FLARE_LANGUAGE_MODEL_ONLY='$FLARE_LANGUAGE_MODEL_ONLY' (expected 0 or 1)." >&2
    exit 1
    ;;
esac

case "$FLARE_NO_GPU_KV_CODEC" in
  auto|1|on|0|off) ;;
  *)
    echo "ERROR: Unknown FLARE_NO_GPU_KV_CODEC='$FLARE_NO_GPU_KV_CODEC' (expected auto, 1/on, or 0/off)." >&2
    exit 1
    ;;
esac

MAX_CONC_LIMIT=64
if [[ "$MODEL" == "glimmer" ]]; then
  MAX_CONC_LIMIT=32
fi
if ! _uint_in_range "$FLARE_MAX_CONCURRENCY" 1 "$MAX_CONC_LIMIT"; then
  echo "ERROR: Invalid FLARE_MAX_CONCURRENCY='$FLARE_MAX_CONCURRENCY' (expected canonical integer 1..${MAX_CONC_LIMIT} for MODEL=${MODEL})." >&2
  exit 1
fi
if [[ "$MODEL" == "nano" && "$FLARE_LANGUAGE_MODEL_ONLY" == "1" ]]; then
  echo "ERROR: FLARE_LANGUAGE_MODEL_ONLY=1 is not supported for MODEL=nano upstream (Mistral 5 vision tower is not declared separable in hyperflare-blackwell-recipes; text-only export is Glimmer-only)." >&2
  exit 1
fi
if [[ "$FLARE_LANGUAGE_MODEL_ONLY" != "1" ]]; then
  if ! _uint_in_range "$FLARE_IMAGE_CONCURRENCY" 1 "$FLARE_MAX_CONCURRENCY"; then
    echo "ERROR: Invalid FLARE_IMAGE_CONCURRENCY='$FLARE_IMAGE_CONCURRENCY' (expected canonical integer 1..${FLARE_MAX_CONCURRENCY})." >&2
    if [[ "$MODEL" == "glimmer" ]]; then
      echo "       Set FLARE_IMAGE_CONCURRENCY=${FLARE_MAX_CONCURRENCY} (or <= ${FLARE_MAX_CONCURRENCY}), or FLARE_LANGUAGE_MODEL_ONLY=1." >&2
    else
      echo "       Set FLARE_IMAGE_CONCURRENCY=${FLARE_MAX_CONCURRENCY} (or <= ${FLARE_MAX_CONCURRENCY})." >&2
    fi
    exit 1
  fi
fi
if ! _uint_in_range "$FLARE_SPEC_TOKEN_CAPACITY" 1 65536; then
  echo "ERROR: Invalid FLARE_SPEC_TOKEN_CAPACITY='$FLARE_SPEC_TOKEN_CAPACITY' (expected canonical integer >= 1)." >&2
  exit 1
fi
if [[ -n "$FLARE_SPEC_GRAPH_BUDGET" ]]; then
  if ! _uint_in_range "$FLARE_SPEC_GRAPH_BUDGET" 1 1024; then
    echo "ERROR: Invalid FLARE_SPEC_GRAPH_BUDGET='$FLARE_SPEC_GRAPH_BUDGET' (expected canonical integer >= 1)." >&2
    exit 1
  fi
fi
case "$FLARE_INCLUDE_NO_MTP" in
  0|1) ;;
  *)
    echo "ERROR: Unknown FLARE_INCLUDE_NO_MTP='$FLARE_INCLUDE_NO_MTP' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
case "$NANO_NO_STREAM_OVERLAP" in
  0|1) ;;
  *)
    echo "ERROR: Unknown NANO_NO_STREAM_OVERLAP='$NANO_NO_STREAM_OVERLAP' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
case "$FLARE_REUSE_WEIGHTS" in
  0|1) ;;
  *)
    echo "ERROR: Invalid FLARE_REUSE_WEIGHTS='$FLARE_REUSE_WEIGHTS' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
if [[ -n "$FLARE_COMPILE_WORKERS" ]]; then
  if ! _uint_in_range "$FLARE_COMPILE_WORKERS" 1 256; then
    echo "ERROR: Invalid FLARE_COMPILE_WORKERS='$FLARE_COMPILE_WORKERS' (expected canonical integer 1..256)." >&2
    exit 1
  fi
fi
case "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" in
  0|1) ;;
  *)
    echo "ERROR: Invalid FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION='$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION' (expected 0 or 1)." >&2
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
EXPORT_PIN_CPUS="$(_resolve_export_cpu_affinity)"
if [[ -n "$B12X_COMPILE_WORKERS" ]]; then
  if ! _uint_in_range "$B12X_COMPILE_WORKERS" 1 1024; then
    echo "ERROR: Invalid B12X_COMPILE_WORKERS='$B12X_COMPILE_WORKERS' (expected canonical integer >= 1)." >&2
    exit 1
  fi
fi
B12X_MANIFEST_JSON="$(_collect_b12x_manifest_json)"

case "$NANO_PACKED_PREFILL" in
  0|1) ;;
  *)
    echo "ERROR: Unknown NANO_PACKED_PREFILL='$NANO_PACKED_PREFILL' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
case "$NANO_MIXED_PREFILL" in
  0|1) ;;
  *)
    echo "ERROR: Unknown NANO_MIXED_PREFILL='$NANO_MIXED_PREFILL' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
if [[ -n "$NANO_MTP_LOCAL_WINDOW" ]]; then
  if ! _uint_in_range "$NANO_MTP_LOCAL_WINDOW" 16 1048576; then
    echo "ERROR: Invalid NANO_MTP_LOCAL_WINDOW='$NANO_MTP_LOCAL_WINDOW' (expected canonical integer >= 16, e.g. 256)." >&2
    exit 1
  fi
fi

if [[ -n "$FLARE_PREFILL_CHUNK_SIZE" ]]; then
  if ! _uint_in_range "$FLARE_PREFILL_CHUNK_SIZE" 64 1048576 || (( FLARE_PREFILL_CHUNK_SIZE % 64 != 0 )); then
    echo "ERROR: Invalid FLARE_PREFILL_CHUNK_SIZE='$FLARE_PREFILL_CHUNK_SIZE' (expected canonical integer 64..1048576 and a multiple of 64)." >&2
    exit 1
  fi
fi

case "$NANO_MOE_W2_COMPACT" in
  ""|e4m1) ;;
  auto|e3m1)
    echo "ERROR: NANO_MOE_W2_COMPACT='$NANO_MOE_W2_COMPACT' is LOSSY 5-bit on Nano (auto selects e3m1 on all 29 Nano MoE layers)." >&2
    echo "       Use NANO_MOE_W2_COMPACT=e4m1 for 6-bit bit-exact lossless compact-sparse MoE (#746/#786)." >&2
    exit 1
    ;;
  *)
    echo "ERROR: Unknown NANO_MOE_W2_COMPACT='$NANO_MOE_W2_COMPACT' (expected empty or e4m1)." >&2
    exit 1
    ;;
esac

case "$NANO_DENSE_QUANT" in
  ""|mxfp8) ;;
  *)
    echo "ERROR: Unknown NANO_DENSE_QUANT='$NANO_DENSE_QUANT' (expected empty or mxfp8)." >&2
    exit 1
    ;;
esac

case "$DRAFT_HEAD_QUANT" in
  ""|none|nvfp4|mxfp8) ;;
  *)
    echo "ERROR: Unknown DRAFT_HEAD_QUANT='$DRAFT_HEAD_QUANT' (expected empty, none, nvfp4, or mxfp8)." >&2
    exit 1
    ;;
esac

case "$GLIMMER_DRAFT_HEAD_QUANT" in
  ""|nvfp4|mxfp8) ;;
  *)
    echo "ERROR: Unknown GLIMMER_DRAFT_HEAD_QUANT='$GLIMMER_DRAFT_HEAD_QUANT' (expected empty, nvfp4, or mxfp8)." >&2
    exit 1
    ;;
esac

case "$GLIMMER_DRAFT_BODY_QUANT" in
  ""|nvfp4) ;;
  *)
    echo "ERROR: Unknown GLIMMER_DRAFT_BODY_QUANT='$GLIMMER_DRAFT_BODY_QUANT' (expected empty or nvfp4)." >&2
    exit 1
    ;;
esac

_require_export_flag() {
  local help_text="$1" flag="$2" env_name="$3"
  if ! grep -Fq -- "$flag" <<< "$help_text"; then
    echo "ERROR: $env_name requested $flag, but installed hyperflare-recipes does not support it." >&2
    echo "Update to latest upstream main with: ./scripts/hyperflare-build.sh" >&2
    exit 1
  fi
}

IGNITION_BIN="$FLARE_ROOT/recipes/.venv/bin/ignition"
if [[ ! -x "$IGNITION_BIN" ]]; then
  echo "ERROR: ignition CLI not found at $IGNITION_BIN. Run ./scripts/hyperflare-build.sh first." >&2
  exit 1
fi

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "ERROR: systemd --user session is not reachable (check XDG_RUNTIME_DIR / DBus over SSH)." >&2
  exit 1
fi

# Prevent UMA OOM during export when another LLM server is currently holding unified memory.
_assert_no_other_engines export
if [[ "${FORCE:-0}" != "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  ACTIVE_GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -n "$ACTIVE_GPU_APPS" ]]; then
    echo "ERROR: Another CUDA compute process is currently holding GPU/UMA memory during export:" >&2
    echo "$ACTIVE_GPU_APPS" >&2
    echo "Stop running servers first (./scripts/hyperflare-stop.sh / ./scripts/llama-swap-stop.sh / ./scripts/stop.sh) or set FORCE=1." >&2
    exit 1
  fi
fi

mkdir -p "$FLARE_ROOT"

# Resolve installed ignition capabilities ONCE in the parent shell (fails loudly on broken ignition).
_flare_init_ignition_caps "$MODEL" 1

EXPORT_ARGS=()
MANIFEST_JSON=""
RECORD_KEY=""
RECORDED_DRAFT_TOKENS=""

if [[ "$MODEL" == "nano" ]]; then
  if [[ ! -f "$NANO_MODEL_DIR/params.json" || ! -f "$NANO_MODEL_DIR/tekken.json" ]]; then
    echo "ERROR: Mistral 5 Nano checkpoint not found in $NANO_MODEL_DIR. Run MODEL=nano ./scripts/download.sh first." >&2
    exit 1
  fi

  case "$FLARE_MODE" in
    OPT1)  GDP_QUANT="off" ;;
    OPT2a) GDP_QUANT="mxfp8" ;;
    OPT3)  GDP_QUANT="mxfp8" ;;
    *)
      echo "ERROR: Unknown FLARE_MODE='$FLARE_MODE' (expected OPT1, OPT2a, or OPT3)." >&2
      exit 1
      ;;
  esac
  DRAFT_TOKENS="$(_nano_export_draft_tokens)"
  if (( DRAFT_TOKENS == 0 )); then
    if (( _DRAFT_HEAD_QUANT_EXPLICIT == 1 )) && [[ -n "$DRAFT_HEAD_QUANT" && "$DRAFT_HEAD_QUANT" != "none" ]]; then
      echo "ERROR: DRAFT_HEAD_QUANT='$DRAFT_HEAD_QUANT' requires Nano draft tokens >= 1 (unset DRAFT_HEAD_QUANT or set DRAFT_HEAD_QUANT=none when drafts=0)." >&2
      exit 1
    fi
    if [[ "$FLARE_INCLUDE_NO_MTP" == "1" ]]; then
      echo "ERROR: FLARE_INCLUDE_NO_MTP=1 requires Nano draft tokens >= 1 (draft tokens = 0 already uses --no-mtp)." >&2
      exit 1
    fi
    if [[ "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" ]]; then
      echo "ERROR: FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION=1 requires Nano draft tokens >= 1 (got '$DRAFT_TOKENS')." >&2
      exit 1
    fi
    if [[ -n "$NANO_MTP_LOCAL_WINDOW" || -n "$NANO_MTP_OVERLAY" ]]; then
      echo "ERROR: NANO_MTP_LOCAL_WINDOW / NANO_MTP_OVERLAY require Nano draft tokens >= 1 (got '$DRAFT_TOKENS')." >&2
      exit 1
    fi
    DRAFT_HEAD_QUANT="none"
  else
    if (( FLARE_SPEC_TOKEN_CAPACITY < DRAFT_TOKENS + 1 )); then
      echo "ERROR: FLARE_SPEC_TOKEN_CAPACITY ($FLARE_SPEC_TOKEN_CAPACITY) must be >= draft_tokens + 1 ($((DRAFT_TOKENS + 1)))." >&2
      exit 1
    fi
  fi

  # Probe Nano recipe help once in the parent shell if any explicit flag needs verification.
  if [[ "$FLARE_LM_HEAD_QUANT" == "bf12" || "$FLARE_EXPERT_SCALE_COMPRESSION" == "csf" || "$FLARE_EXPERT_SCALE_COMPRESSION" == "native" || -n "$NANO_MOE_W2_COMPACT" || "$NANO_PACKED_PREFILL" == "1" || "$NANO_MIXED_PREFILL" == "1" || -n "$NANO_MTP_LOCAL_WINDOW" || -n "$NANO_MTP_OVERLAY" || "$NANO_NO_STREAM_OVERLAP" == "1" || "$FLARE_INCLUDE_NO_MTP" == "1" || "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" || "$NANO_DENSE_QUANT" == "mxfp8" ]]; then
    _flare_probe_ignition_nano_help 1
  fi
  NANO_HELP="$FLARE_IGN_NANO_HELP"

  LM_HEAD_FLAG=()
  LM_HEAD_LABEL="bf16"
  if [[ "$FLARE_EFF_NANO_LM_HEAD" == "bf12" ]]; then
    if [[ "$FLARE_LM_HEAD_QUANT" == "bf12" ]]; then
      _require_export_flag "$NANO_HELP" "--lm-head-quantization" "FLARE_LM_HEAD_QUANT"
    fi
    LM_HEAD_FLAG=(--lm-head-quantization bf12)
    LM_HEAD_LABEL="bf12 (bit-exact lossless)"
  elif [[ "$FLARE_LM_HEAD_QUANT" == "auto" ]]; then
    echo "[INFO] --lm-head-quantization bf12 not present in installed hyperflare-recipes; using BF16 lm_head."
    echo "       (Rebuild with ./scripts/hyperflare-build.sh to pick up merged PR #552 from upstream main.)"
  fi

  SCALE_COMP_FLAG=()
  SCALE_COMP_LABEL="native"
  W2_COMPACT_FLAG=()
  if [[ -n "$NANO_MOE_W2_COMPACT" ]]; then
    _require_export_flag "$NANO_HELP" "--moe-w2-compact" "NANO_MOE_W2_COMPACT"
    if [[ "$FLARE_EXPERT_SCALE_COMPRESSION" == "csf" || "$FLARE_EXPERT_SCALE_COMPRESSION" == "native" ]]; then
      echo "[INFO] NANO_MOE_W2_COMPACT=${NANO_MOE_W2_COMPACT} supersedes FLARE_EXPERT_SCALE_COMPRESSION=${FLARE_EXPERT_SCALE_COMPRESSION} (omitting --expert-scale-compression)."
    fi
    W2_COMPACT_FLAG=(--moe-w2-compact "$NANO_MOE_W2_COMPACT")
    SCALE_COMP_LABEL="w2-compact-${NANO_MOE_W2_COMPACT} (bit-exact lossless)"
  elif [[ "$FLARE_EFF_NANO_EXPERT_SCALE" == "csf" ]]; then
    if [[ "$FLARE_EXPERT_SCALE_COMPRESSION" == "csf" ]]; then
      _require_export_flag "$NANO_HELP" "--expert-scale-compression" "FLARE_EXPERT_SCALE_COMPRESSION"
    fi
    SCALE_COMP_FLAG=(--expert-scale-compression csf)
    SCALE_COMP_LABEL="csf (lossless)"
  elif [[ "$FLARE_EXPERT_SCALE_COMPRESSION" == "native" ]]; then
    _require_export_flag "$NANO_HELP" "--expert-scale-compression" "FLARE_EXPERT_SCALE_COMPRESSION"
    SCALE_COMP_FLAG=(--expert-scale-compression native)
    SCALE_COMP_LABEL="native"
  fi

  PREFILL_CHUNK="${FLARE_PREFILL_CHUNK_SIZE:-4096}"
  if (( PREFILL_CHUNK < 3136 )); then
    echo "ERROR: MODEL=nano requires FLARE_PREFILL_CHUNK_SIZE >= 3136 (smallest 64-token-aligned multiple >= 3080 Pixtral vision tokens; got ${PREFILL_CHUNK})." >&2
    exit 1
  fi

  # Clean symlinked staging dir so MODEL_DIR is never mutated and metadata stays excluded.
  STAGE_DIR="$FLARE_ROOT/model-stage-nano"
  rm -rf "$STAGE_DIR"
  mkdir -p "$STAGE_DIR"
  for item in "$NANO_MODEL_DIR"/*; do
    base="$(basename "$item")"
    [[ "$base" == "abliteration_edit.safetensors" ]] && continue
    ln -s "$item" "$STAGE_DIR/$base"
  done
  if [[ ! -f "$STAGE_DIR/config.json" ]]; then
    printf '{"architectures": ["Mistral5ForConditionalGeneration"]}\n' > "$STAGE_DIR/config.json"
  fi
  if [[ -f "$STAGE_DIR/consolidated.safetensors.index.json" && ! -e "$STAGE_DIR/model.safetensors.index.json" ]]; then
    ln -s consolidated.safetensors.index.json "$STAGE_DIR/model.safetensors.index.json"
  fi

  EXPORT_ARGS=(
    "$IGNITION_BIN" export "$STAGE_DIR"
    --repo-id "$NANO_HF_REPO"
    --gpus 0
    --max-concurrency "$FLARE_MAX_CONCURRENCY"
    --image-concurrency "$FLARE_IMAGE_CONCURRENCY"
    --prefill-chunk-size "$PREFILL_CHUNK"
    --autotune-effort "$FLARE_AUTOTUNE_EFFORT"
    --verbose
  )
  if (( DRAFT_TOKENS == 0 )); then
    EXPORT_ARGS+=(--no-mtp)
  else
    EXPORT_ARGS+=(
      --mtp-draft-tokens "$DRAFT_TOKENS"
      --speculative-token-capacity "$FLARE_SPEC_TOKEN_CAPACITY"
    )
    if [[ "$FLARE_INCLUDE_NO_MTP" == "1" ]]; then
      _require_export_flag "$NANO_HELP" "--include-no-mtp" "FLARE_INCLUDE_NO_MTP"
      EXPORT_ARGS+=(--include-no-mtp)
    fi
    if [[ "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" ]]; then
      _require_export_flag "$NANO_HELP" "--no-mtp-adaptive-verification" "FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION"
      EXPORT_ARGS+=(--no-mtp-adaptive-verification)
    fi
    if [[ -n "$DRAFT_HEAD_QUANT" && "$DRAFT_HEAD_QUANT" != "none" ]]; then
      EXPORT_ARGS+=(--draft-head-quantization "$DRAFT_HEAD_QUANT")
    fi
  fi
  if [[ "$NANO_PACKED_PREFILL" == "1" ]]; then
    _require_export_flag "$NANO_HELP" "--packed-prefill" "NANO_PACKED_PREFILL"
    EXPORT_ARGS+=(--packed-prefill)
  fi
  if [[ "$NANO_MIXED_PREFILL" == "1" ]]; then
    _require_export_flag "$NANO_HELP" "--mixed-prefill" "NANO_MIXED_PREFILL"
    EXPORT_ARGS+=(--mixed-prefill)
  fi
  if [[ -n "$NANO_MTP_LOCAL_WINDOW" ]]; then
    if [[ "$NANO_PACKED_PREFILL" == "1" || "$NANO_MIXED_PREFILL" == "1" ]]; then
      echo "ERROR: NANO_MTP_LOCAL_WINDOW cannot be combined with NANO_PACKED_PREFILL=1 or NANO_MIXED_PREFILL=1 (rejected upstream by mistral5 recipe)." >&2
      exit 1
    fi
    _require_export_flag "$NANO_HELP" "--mtp-local-window" "NANO_MTP_LOCAL_WINDOW"
    EXPORT_ARGS+=(--mtp-local-window "$NANO_MTP_LOCAL_WINDOW")
    if [[ -z "$NANO_MTP_OVERLAY" ]]; then
      echo "[WARN] NANO_MTP_LOCAL_WINDOW=${NANO_MTP_LOCAL_WINDOW} without NANO_MTP_OVERLAY can reduce long-context draft acceptance (docs/models/mistral.md:319)."
    fi
  fi
  if [[ -n "$NANO_MTP_OVERLAY" ]]; then
    if [[ -z "${NANO_MTP_OVERLAY//[[:space:]]/}" ]]; then
      echo "ERROR: Invalid NANO_MTP_OVERLAY='$NANO_MTP_OVERLAY' (must not be whitespace-only)." >&2
      exit 1
    fi
    NANO_MTP_OVERLAY_ABS="$(_abs_path "$NANO_MTP_OVERLAY")"
    if [[ ! -f "$NANO_MTP_OVERLAY_ABS" ]]; then
      echo "ERROR: NANO_MTP_OVERLAY file not found: '$NANO_MTP_OVERLAY_ABS'." >&2
      exit 1
    fi
    if [[ "$NANO_MIXED_PREFILL" == "1" ]]; then
      echo "[INFO] Note: NANO_MIXED_PREFILL=1 cannot accompany --mtp-overlay if the overlay includes GlobalKVTap (mistral5/bootstrap.py:831)."
    fi
    _require_export_flag "$NANO_HELP" "--mtp-overlay" "NANO_MTP_OVERLAY"
    EXPORT_ARGS+=(--mtp-overlay "$NANO_MTP_OVERLAY_ABS")
  fi
  if [[ "$NANO_NO_STREAM_OVERLAP" == "1" ]]; then
    _require_export_flag "$NANO_HELP" "--no-stream-overlap" "NANO_NO_STREAM_OVERLAP"
    EXPORT_ARGS+=(--no-stream-overlap)
  fi
  if [[ "$GDP_QUANT" == "mxfp8" ]]; then
    EXPORT_ARGS+=(--gdp-quantization mxfp8)
  fi
  if (( ${#LM_HEAD_FLAG[@]} > 0 )); then
    EXPORT_ARGS+=("${LM_HEAD_FLAG[@]}")
  fi
  if (( ${#SCALE_COMP_FLAG[@]} > 0 )); then
    EXPORT_ARGS+=("${SCALE_COMP_FLAG[@]}")
  fi
  if (( ${#W2_COMPACT_FLAG[@]} > 0 )); then
    EXPORT_ARGS+=("${W2_COMPACT_FLAG[@]}")
  fi
  if [[ "$NANO_DENSE_QUANT" == "mxfp8" ]]; then
    _require_export_flag "$NANO_HELP" "--dense-quantization" "NANO_DENSE_QUANT"
    EXPORT_ARGS+=(--dense-quantization mxfp8)
    echo "[WARN] NANO_DENSE_QUANT=mxfp8 is LOSSY (#812) AND silently disables persistent decode megakernels (not recommended). Default OPT1 remains checkpoint-precision dense weights."
  fi

  MANIFEST_JSON="$(_flare_core_manifest_json nano)"
  RECORD_KEY="$(_flare_record_key_from_manifest nano "$MANIFEST_JSON")"
  RECORDED_DRAFT_TOKENS="$DRAFT_TOKENS"
  echo "=== Exporting HyperFlare core (MODEL=nano, key=$RECORD_KEY, FLARE_MODE=$FLARE_MODE, GDP=$GDP_QUANT, dense=${NANO_DENSE_QUANT:-checkpoint}, lm_head=$LM_HEAD_LABEL, scales=$SCALE_COMP_LABEL, MTP k=$DRAFT_TOKENS, include_no_mtp=$FLARE_INCLUDE_NO_MTP, draft_head=$DRAFT_HEAD_QUANT, max_conc=$FLARE_MAX_CONCURRENCY, img_conc=$FLARE_IMAGE_CONCURRENCY, spec_cap=$([[ "$DRAFT_TOKENS" == "0" ]] && echo off || echo "$FLARE_SPEC_TOKEN_CAPACITY"), packed_pf=$NANO_PACKED_PREFILL, mixed_pf=$NANO_MIXED_PREFILL, mtp_local_win=${NANO_MTP_LOCAL_WINDOW:-off}, no_stream_overlap=$NANO_NO_STREAM_OVERLAP, prefill_chunk=$PREFILL_CHUNK, autotune=$FLARE_AUTOTUNE_EFFORT) ==="

elif [[ "$MODEL" == "glimmer" ]]; then
  if [[ ! -f "$GLIMMER_MODEL_DIR/config.json" || ! -f "$GLIMMER_MODEL_DIR/model.safetensors.index.json" ]]; then
    echo "ERROR: Muse Glimmer 1.5 checkpoint not found in $GLIMMER_MODEL_DIR. Run MODEL=glimmer ./scripts/download.sh first." >&2
    exit 1
  fi
  case "$GLIMMER_KV_DTYPE" in
    fp8|bf16) ;;
    *)
      echo "ERROR: Unknown GLIMMER_KV_DTYPE='$GLIMMER_KV_DTYPE' (expected fp8 or bf16)." >&2
      exit 1
      ;;
  esac

  DRAFT_TOKENS="$(_glimmer_export_draft_tokens)"

  if (( DRAFT_TOKENS == 0 )); then
    if [[ -n "$GLIMMER_DRAFT_HEAD_QUANT" || -n "$GLIMMER_DRAFT_BODY_QUANT" || -n "$FLARE_SPEC_GRAPH_BUDGET" || "$FLARE_INCLUDE_NO_MTP" == "1" || "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" ]]; then
      echo "ERROR: GLIMMER_DRAFT_HEAD_QUANT / GLIMMER_DRAFT_BODY_QUANT / FLARE_SPEC_GRAPH_BUDGET / FLARE_INCLUDE_NO_MTP / FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION require Glimmer draft tokens >= 1 (draft tokens = 0 uses --no-mtp)." >&2
      exit 1
    fi
  else
    if (( FLARE_SPEC_TOKEN_CAPACITY < DRAFT_TOKENS + 1 )); then
      echo "ERROR: FLARE_SPEC_TOKEN_CAPACITY ($FLARE_SPEC_TOKEN_CAPACITY) must be >= draft_tokens + 1 ($((DRAFT_TOKENS + 1)))." >&2
      exit 1
    fi
    if [[ -n "$FLARE_SPEC_GRAPH_BUDGET" ]]; then
      python3 - "$FLARE_MAX_CONCURRENCY" "$DRAFT_TOKENS" "$FLARE_SPEC_TOKEN_CAPACITY" "$FLARE_SPEC_GRAPH_BUDGET" <<'PY'
import sys
# Exact port of upstream ignition/components/capacity.py packed_speculative_shapes minimum endpoints check.
max_c, k, cap, budget = [int(x) for x in sys.argv[1:]]
width = k + 1
req_cap = 1 << (max_c - 1).bit_length()
batches = [b for b in (1, 2, 4, 6, 8, 16, 32, 64) if b <= req_cap]
points = [2]
p = 4
while p <= cap:
    points.append(p)
    half = p + (p // 2)
    if half <= cap:
        points.append(half)
    p *= 2
endpoints = set()
eligible = 0
for b in batches:
    upper = min(cap, b * width)
    if b + 1 > upper:
        continue
    eligible += 1
    raw_floor = 2 if b == 1 else (4 if b == 2 else b + (b + 1) // 2)
    lower = next((pt for pt in points if raw_floor <= pt <= upper), upper)
    endpoints.update(((b, lower), (b, upper)))
if budget < len(endpoints):
    word = "bucket" if eligible == 1 else "buckets"
    sys.stderr.write(
        f"ERROR: FLARE_SPEC_GRAPH_BUDGET={budget} is too small for C={max_c}, drafts={k}, spec_cap={cap}: "
        f"upstream requires at least {len(endpoints)} to cover packed capacity endpoints across {eligible} eligible request {word}.\n"
    )
    sys.exit(1)
PY
    fi
    if [[ ! -s "$GLIMMER_ASSISTANT_DIR/config.json" || ! -s "$GLIMMER_ASSISTANT_DIR/model.safetensors" ]]; then
      echo "ERROR: DFlash-2 assistant not found in $GLIMMER_ASSISTANT_DIR." >&2
      echo "Run: MODEL=glimmer GLIMMER_ASSISTANT_REPO=$GLIMMER_ASSISTANT_REPO ./scripts/download.sh" >&2
      exit 1
    fi
  fi

  if [[ -n "$GLIMMER_DRAFT_HEAD_QUANT" ]]; then
    LM_HEAD_ALGO="$(python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1]))
ql = (cfg.get("quantization_config") or {}).get("quantized_layers") or {}
entry = ql.get("lm_head")
if isinstance(entry, dict):
    print(entry.get("quant_algo") or "QUANTIZED")
elif entry is not None:
    print("QUANTIZED")
else:
    print("")
' "$GLIMMER_MODEL_DIR/config.json" 2>/dev/null || true)"
    if [[ "$GLIMMER_DRAFT_HEAD_QUANT" == "nvfp4" && ( "$LM_HEAD_ALGO" == "W4A16_NVFP4" || "$LM_HEAD_ALGO" == "NVFP4" ) ]]; then
      echo "ERROR: GLIMMER_DRAFT_HEAD_QUANT=nvfp4 (#805) is redundant and rejected by upstream hyperflare-recipes when the checkpoint lm_head is already ${LM_HEAD_ALGO} (such as satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated)." >&2
      echo "       Use GLIMMER_DRAFT_BODY_QUANT=nvfp4 (#807) instead, or reserve GLIMMER_DRAFT_HEAD_QUANT=nvfp4 for FP8/BF16-lm_head checkpoints." >&2
      exit 1
    fi
    if [[ "$GLIMMER_DRAFT_HEAD_QUANT" == "mxfp8" && -n "$LM_HEAD_ALGO" ]]; then
      echo "ERROR: GLIMMER_DRAFT_HEAD_QUANT=mxfp8 (#805) requires an unquantized BF16 lm_head, but this checkpoint lm_head is ${LM_HEAD_ALGO}." >&2
      echo "       Use GLIMMER_DRAFT_BODY_QUANT=nvfp4 (#807) instead." >&2
      exit 1
    fi
  fi

  # Clean symlinked staging dir (links selected GLIMMER_ASSISTANT_DIR as assistant/, excludes oblique-ablation.safetensors).
  STAGE_DIR="$FLARE_ROOT/model-stage-glimmer"
  rm -rf "$STAGE_DIR"
  mkdir -p "$STAGE_DIR"
  for item in "$GLIMMER_MODEL_DIR"/*; do
    base="$(basename "$item")"
    [[ "$base" == "oblique-ablation.safetensors" ]] && continue
    [[ "$base" == "assistant" || "$base" == assistant-* ]] && continue
    ln -s "$item" "$STAGE_DIR/$base"
  done
  if (( DRAFT_TOKENS > 0 )); then
    ln -s "$GLIMMER_ASSISTANT_DIR" "$STAGE_DIR/assistant"
  fi

  PREFILL_CHUNK="${FLARE_PREFILL_CHUNK_SIZE:-2048}"
  EXPORT_ARGS=(
    "$IGNITION_BIN" export "$STAGE_DIR"
    --repo-id "$GLIMMER_HF_REPO"
    --gpus 0
    --max-concurrency "$FLARE_MAX_CONCURRENCY"
    --prefill-chunk-size "$PREFILL_CHUNK"
    --kv-cache-dtype "$GLIMMER_KV_DTYPE"
    --autotune-effort "$FLARE_AUTOTUNE_EFFORT"
    --verbose
  )

  GLIMMER_HELP=""
  if [[ -n "$GLIMMER_DRAFT_HEAD_QUANT" || -n "$GLIMMER_DRAFT_BODY_QUANT" || "$FLARE_LANGUAGE_MODEL_ONLY" == "1" || -n "$FLARE_SPEC_GRAPH_BUDGET" || "$FLARE_INCLUDE_NO_MTP" == "1" || "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" ]]; then
    GLIMMER_HELP_RC=0
    GLIMMER_HELP="$("$IGNITION_BIN" export muse-glimmer-1.5-30b-nvfp4 --help 2>&1)" || GLIMMER_HELP_RC=$?
    if (( GLIMMER_HELP_RC != 0 )) || ! grep -qE -- '--mtp-draft-tokens|--kv-cache-dtype' <<< "$GLIMMER_HELP"; then
      GLIMMER_HELP_RC=0
      GLIMMER_HELP="$("$IGNITION_BIN" export "$STAGE_DIR" --help 2>&1)" || GLIMMER_HELP_RC=$?
      if (( GLIMMER_HELP_RC != 0 )); then
        echo "ERROR: Failed to probe Glimmer export --help (exit ${GLIMMER_HELP_RC})." >&2
        exit 1
      fi
    fi
  fi
  if [[ "$FLARE_LANGUAGE_MODEL_ONLY" == "1" ]]; then
    _require_export_flag "$GLIMMER_HELP" "--language-model-only" "FLARE_LANGUAGE_MODEL_ONLY"
    EXPORT_ARGS+=(--language-model-only)
  else
    EXPORT_ARGS+=(--image-concurrency "$FLARE_IMAGE_CONCURRENCY")
  fi
  if (( DRAFT_TOKENS == 0 )); then
    # Use --no-mtp (not --mtp-draft-tokens 0) so upstream muse_glimmer sets plan.speculation=None and never triggers snapshot_download.
    EXPORT_ARGS+=(--no-mtp)
  else
    EXPORT_ARGS+=(
      --mtp-draft-tokens "$DRAFT_TOKENS"
      --speculative-token-capacity "$FLARE_SPEC_TOKEN_CAPACITY"
    )
    if [[ "$FLARE_INCLUDE_NO_MTP" == "1" ]]; then
      _require_export_flag "$GLIMMER_HELP" "--include-no-mtp" "FLARE_INCLUDE_NO_MTP"
      EXPORT_ARGS+=(--include-no-mtp)
    fi
    if [[ "$FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION" == "1" ]]; then
      _require_export_flag "$GLIMMER_HELP" "--no-mtp-adaptive-verification" "FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION"
      EXPORT_ARGS+=(--no-mtp-adaptive-verification)
    fi
    if [[ -n "$FLARE_SPEC_GRAPH_BUDGET" ]]; then
      _require_export_flag "$GLIMMER_HELP" "--speculative-graph-budget" "FLARE_SPEC_GRAPH_BUDGET"
      EXPORT_ARGS+=(--speculative-graph-budget "$FLARE_SPEC_GRAPH_BUDGET")
    elif (( FLARE_MAX_CONCURRENCY >= 4 )); then
      echo "[INFO] Tip: On GB10/SM121 at C>=4, default Glimmer graph budget=16 skips the 32-token bucket (jumping 24->48 across SM121's M=32 A16/W4A4 MLP crossover). Set FLARE_SPEC_GRAPH_BUDGET=32 for a 100% lossless fix."
    fi
    if [[ -n "$GLIMMER_DRAFT_HEAD_QUANT" ]]; then
      _require_export_flag "$GLIMMER_HELP" "--draft-head-quantization" "GLIMMER_DRAFT_HEAD_QUANT"
      EXPORT_ARGS+=(--draft-head-quantization "$GLIMMER_DRAFT_HEAD_QUANT")
    fi
    if [[ -n "$GLIMMER_DRAFT_BODY_QUANT" ]]; then
      _require_export_flag "$GLIMMER_HELP" "--draft-body-quantization" "GLIMMER_DRAFT_BODY_QUANT"
      EXPORT_ARGS+=(--draft-body-quantization "$GLIMMER_DRAFT_BODY_QUANT")
    fi
  fi

  MANIFEST_JSON="$(_flare_core_manifest_json glimmer)"
  RECORD_KEY="$(_flare_record_key_from_manifest glimmer "$MANIFEST_JSON")"
  RECORDED_DRAFT_TOKENS="$DRAFT_TOKENS"
  echo "=== Exporting HyperFlare core (MODEL=glimmer, key=$RECORD_KEY, KV=$GLIMMER_KV_DTYPE, DFlash-2 drafts=$DRAFT_TOKENS, include_no_mtp=$FLARE_INCLUDE_NO_MTP, assistant=$([[ "$DRAFT_TOKENS" == "0" ]] && echo none || basename "$GLIMMER_ASSISTANT_DIR"), draft_head=${GLIMMER_DRAFT_HEAD_QUANT:-checkpoint}, draft_body=${GLIMMER_DRAFT_BODY_QUANT:-checkpoint}, max_conc=$FLARE_MAX_CONCURRENCY, img_conc=$([[ "$FLARE_LANGUAGE_MODEL_ONLY" == "1" ]] && echo off || echo "$FLARE_IMAGE_CONCURRENCY"), spec_cap=$([[ "$DRAFT_TOKENS" == "0" ]] && echo off || echo "$FLARE_SPEC_TOKEN_CAPACITY"), graph_budget=${FLARE_SPEC_GRAPH_BUDGET:-default}, prefill_chunk=$PREFILL_CHUNK, text_only=$FLARE_LANGUAGE_MODEL_ONLY, Vision=$([[ "$FLARE_LANGUAGE_MODEL_ONLY" == "1" ]] && echo off || echo 50L), autotune=$FLARE_AUTOTUNE_EFFORT) ==="
fi

# Optional NVIDIA/hyperflare-inference#1302: reclaim KV-codec SMs (conditional on driver/CUDA alignment).
if [[ "$FLARE_EFF_NO_GPU_KV_CODEC" == "1" ]]; then
  if [[ "$FLARE_NO_GPU_KV_CODEC" == "1" || "$FLARE_NO_GPU_KV_CODEC" == "on" ]]; then
    _flare_probe_ignition_top_help 1
    if ! grep -Fq -- "--no-gpu-kv-codec" <<< "$FLARE_IGN_TOP_HELP"; then
      echo "ERROR: FLARE_NO_GPU_KV_CODEC=$FLARE_NO_GPU_KV_CODEC requested --no-gpu-kv-codec, but installed ignition does not support it." >&2
      echo "       Rebuild with: HYPERFLARE_PR_NUMBERS=1302 ./scripts/hyperflare-build.sh  (or once #1302 lands on upstream main)." >&2
      exit 1
    fi
  fi
  EXPORT_ARGS+=(--no-gpu-kv-codec)
  echo "[INFO] Enabling --no-gpu-kv-codec (#1302: reclaims KV-codec Green-Context SMs depending on driver/CUDA alignment)."
fi

if [[ "$FLARE_REUSE_WEIGHTS" == "1" ]]; then
  _flare_probe_ignition_top_help 1
  _require_export_flag "$FLARE_IGN_TOP_HELP" "--reuse-weights" "FLARE_REUSE_WEIGHTS"
  EXPORT_ARGS+=(--reuse-weights)
  echo "[INFO] Enabling --reuse-weights (skips re-hashing/quantizing cached default weights for faster A/B re-exports)."
fi

if [[ -n "$FLARE_COMPILE_WORKERS" ]]; then
  _flare_probe_ignition_top_help 1
  if ! grep -Fq -- "--compile-workers" <<< "$FLARE_IGN_TOP_HELP" && ! grep -Fq -- "--compile-workers" <<< "${NANO_HELP:-}${GLIMMER_HELP:-}"; then
    echo "ERROR: FLARE_COMPILE_WORKERS='$FLARE_COMPILE_WORKERS' requested --compile-workers, but installed ignition does not support it." >&2
    exit 1
  fi
  EXPORT_ARGS+=(--compile-workers "$FLARE_COMPILE_WORKERS")
fi

if [[ "$FLARE_LOCK_GPU_CLOCKS" == "1" ]]; then
  EXPORT_ARGS+=(--lock-gpu-clocks)
fi

# Intentionally do NOT set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:*:
# upstream ignition/preparation/aot.py expects default CUDACachingAllocator for single-segment capture pool planning.
# Forward allowlisted FlashInfer b12x toggles cleanly and sanitize allocator + unselected/ambient B12X_* variables
# inherited from systemd user manager via UnsetEnvironment= (reading show-environment over stdin so unrelated
# manager secrets never appear in process argv).
ENV_ARGS=(
  --setenv="HOME=$HOME"
  --setenv="PYTHONUNBUFFERED=1"
)
if [[ -n "${CUDA_HOME:-}" ]]; then
  ENV_ARGS+=(--setenv="CUDA_HOME=$CUDA_HOME")
fi
if [[ "$SPARK_MALLOC_TRIM" == "1" ]]; then
  ENV_ARGS+=(
    --setenv=MALLOC_ARENA_MAX=4
    --setenv=MALLOC_MMAP_THRESHOLD_=65536
    --setenv=MALLOC_TRIM_THRESHOLD_=65536
  )
fi
if [[ -n "$EXPORT_PIN_CPUS" ]]; then
  ENV_ARGS+=(--property="CPUAffinity=$EXPORT_PIN_CPUS")
fi

SELECTED_B12X_KEYS=()
B12X_LOG=()
while IFS=$'\t' read -r _bk _bv; do
  [[ -z "$_bk" ]] && continue
  ENV_ARGS+=(--setenv="${_bk}=${_bv}")
  SELECTED_B12X_KEYS+=("$_bk")
  B12X_LOG+=("${_bk}=${_bv}")
done < <(python3 -c '
import json, sys
for k, v in sorted(json.loads(sys.argv[1]).items()):
    print(f"{k}\t{v}")
' "$B12X_MANIFEST_JSON")
unset _bk _bv
if [[ "$B12X_TURBO_ATTN" == "1" ]]; then
  echo "[WARN] B12X_TURBO_ATTN=1 enables NON-LOSSLESS FP8 MMA paged attention (verify KLD/quality before use; disables SM121 extend_fp8_kv_repack_d128)."
elif [[ "$B12X_TURBO_ATTN" == "0" ]]; then
  ENV_ARGS+=(--setenv="B12X_TURBO_ATTN=0")
  SELECTED_B12X_KEYS+=(B12X_TURBO_ATTN)
  B12X_LOG+=("B12X_TURBO_ATTN=0")
fi
if [[ -n "$B12X_COMPILE_WORKERS" ]]; then
  ENV_ARGS+=(--setenv="B12X_COMPILE_WORKERS=$B12X_COMPILE_WORKERS")
  SELECTED_B12X_KEYS+=(B12X_COMPILE_WORKERS)
  B12X_LOG+=("B12X_COMPILE_WORKERS=$B12X_COMPILE_WORKERS")
fi
if (( ${#B12X_LOG[@]} > 0 )); then
  echo "[INFO] Forwarding FlashInfer b12x export env: ${B12X_LOG[*]}"
fi

SHOW_ENV_RC=0
SHOW_ENV_OUT="$(systemctl --user show-environment 2>&1)" || SHOW_ENV_RC=$?
if (( SHOW_ENV_RC != 0 )); then
  echo "ERROR: Failed to enumerate systemd --user environment (exit ${SHOW_ENV_RC}); refusing to run export without sanitizing ambient B12X_* variables." >&2
  exit 1
fi
UNSET_ENV_LIST="$(printf '%s\n' "$SHOW_ENV_OUT" | python3 -c '
import re, sys
selected = set(sys.argv[1:])
unset_vars = {
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_NO_CUDA_MEMORY_CACHING",
    "B12X_SM120_CONSUMER_PDL",
    "B12X_SM120_DSMEM_SPLIT",
    "B12X_TC_GEMV_DSMEM_SPLIT",
    "B12X_NVFP4_TC_GEMV_PDL",
    "B12X_MXFP8_TC_GEMV_PDL",
    "B12X_WO_TC_GEMV_PDL",
    "B12X_BF16_GEMV_PDL",
    "B12X_DSA_INDEXER_PDL",
    "B12X_WARP_HIST_TOPK_PDL",
    "B12X_PREFILL_128X256_PDL",
    "B12X_SITU_MOE_PDL",
    "B12X_SPEC_FUSE_PDL",
    "B12X_FUSED_FP8_PREFILL",
    "B12X_DENSE_ATOM_24",
    "B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES",
    "B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES",
    "B12X_TURBO_ATTN",
    "B12X_COMPILE_WORKERS",
}
for line in sys.stdin:
    if "=" not in line:
        continue
    k = line.split("=", 1)[0].strip()
    if re.fullmatch(r"B12X_[A-Za-z0-9_]+", k):
        unset_vars.add(k)
unset_vars -= selected
print(" ".join(sorted(unset_vars)))
' ${SELECTED_B12X_KEYS[@]+"${SELECTED_B12X_KEYS[@]}"} )"
if [[ -n "$UNSET_ENV_LIST" ]]; then
  ENV_ARGS+=(--property="UnsetEnvironment=$UNSET_ENV_LIST")
fi

LOG_FILE="$FLARE_ROOT/export-${RECORD_KEY}.log"
systemd-run --user --wait --pipe --collect \
  --property=LimitMEMLOCK=infinity \
  "${ENV_ARGS[@]}" \
  "${EXPORT_ARGS[@]}" 2>&1 | tee "$LOG_FILE"

EXPORTED_ENTRY="$(awk '/^Exported cache entry: / { sub(/^Exported cache entry: /, ""); path=$0 } END { print path }' "$LOG_FILE")"
if [[ -n "$EXPORTED_ENTRY" ]]; then
  if [[ -d "$EXPORTED_ENTRY" ]]; then
    CORE_FILE="$EXPORTED_ENTRY/model.safetensors"
  else
    CORE_FILE="$EXPORTED_ENTRY"
  fi
  if [[ ! -f "$CORE_FILE" || ! -s "$CORE_FILE" ]]; then
    echo "ERROR: Exported core file is missing or empty: $CORE_FILE (parsed from $LOG_FILE)." >&2
    exit 1
  fi
  printf '%s\n' "$CORE_FILE" > "$FLARE_ROOT/core-${RECORD_KEY}.path"
  printf '%s\n' "$RECORDED_DRAFT_TOKENS" > "$FLARE_ROOT/core-${RECORD_KEY}.mtp"
  printf '%s\n' "$FLARE_MAX_CONCURRENCY" > "$FLARE_ROOT/core-${RECORD_KEY}.concurrency"
  python3 - "$MANIFEST_JSON" "$RECORD_KEY" "$CORE_FILE" "$FLARE_ROOT/core-${RECORD_KEY}.manifest.json" <<'PY'
import json, sys
obj = json.loads(sys.argv[1])
obj["record_key"] = sys.argv[2]
obj["core_path"] = sys.argv[3]
with open(sys.argv[4], "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2, sort_keys=True)
    f.write("\n")
PY
  echo "[OK] Recorded exported core for ${RECORD_KEY} (drafts=${RECORDED_DRAFT_TOKENS}, max_conc=${FLARE_MAX_CONCURRENCY}): $CORE_FILE"
  echo "     Start anytime without repeating export env vars:"
  echo "       MODEL=${MODEL} FLARE_CORE_RECORD=${RECORD_KEY} ./scripts/hyperflare-start.sh"
  echo "       (or $(printf '%s' "$MODEL" | tr '[:lower:]' '[:upper:]')_CORE_RECORD=${RECORD_KEY} ./scripts/llama-swap-start.sh)"
else
  echo "ERROR: Export finished but 'Exported cache entry:' was not found in $LOG_FILE." >&2
  exit 1
fi
