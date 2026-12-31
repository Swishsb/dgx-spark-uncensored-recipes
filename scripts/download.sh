#!/usr/bin/env bash
# Download weights for MODEL=nano (default), MODEL=glimmer, or MODEL=all.
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# Enable high-performance parallel Xet transfer by default for multi-shard 80+ GB checkpoints.
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

_hf_download() {
  if command -v hf >/dev/null 2>&1; then
    hf download "$@"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$@"
  else
    echo "ERROR: Neither 'hf' nor 'huggingface-cli' is installed." >&2
    echo "Install with: uv tool install huggingface-hub  (or: pip install -U huggingface_hub)" >&2
    exit 1
  fi
}

download_nano() {
  mkdir -p "$NANO_MODEL_DIR"
  echo "=== Downloading Mistral 5 Nano Uncensored (~63.3 GB) ==="
  echo "  Repo: $NANO_HF_REPO -> $NANO_MODEL_DIR"
  echo "  Note: Excluding abliteration_edit.safetensors (~1 MB metadata; edit is baked into the 4 shards)."

  local rev_args=()
  if [[ -n "$NANO_HF_REVISION" ]]; then
    rev_args=(--revision "$NANO_HF_REVISION")
  fi
  _hf_download "$NANO_HF_REPO" \
    ${rev_args[@]+"${rev_args[@]}"} \
    --exclude "abliteration_edit.safetensors" \
    --local-dir "$NANO_MODEL_DIR"

  rm -f "$NANO_MODEL_DIR/abliteration_edit.safetensors"

  local required=(
    "params.json"
    "tekken.json"
    "consolidated.safetensors.index.json"
    "consolidated-00001-of-00004.safetensors"
    "consolidated-00002-of-00004.safetensors"
    "consolidated-00003-of-00004.safetensors"
    "consolidated-00004-of-00004.safetensors"
  )
  for f in "${required[@]}"; do
    if [[ ! -s "$NANO_MODEL_DIR/$f" ]]; then
      echo "ERROR: Missing or empty required Nano file: $NANO_MODEL_DIR/$f" >&2
      exit 1
    fi
  done
  echo "[OK] All 7 required Mistral 5 Nano files verified in $NANO_MODEL_DIR."
}

download_glimmer() {
  mkdir -p "$GLIMMER_MODEL_DIR" "$GLIMMER_ASSISTANT_DIR"
  echo "=== Downloading Muse Glimmer 1.5 30B QAT NVFP4 Abliterated (~17.4 GB) ==="
  echo "  Repo: $GLIMMER_HF_REPO -> $GLIMMER_MODEL_DIR"
  echo "  Note: Excluding oblique-ablation.safetensors (low-rank metadata; edit is baked into shard 1)."

  local rev_args=()
  if [[ -n "$GLIMMER_HF_REVISION" ]]; then
    rev_args=(--revision "$GLIMMER_HF_REVISION")
  fi
  _hf_download "$GLIMMER_HF_REPO" \
    ${rev_args[@]+"${rev_args[@]}"} \
    --exclude "oblique-ablation.safetensors" \
    --local-dir "$GLIMMER_MODEL_DIR"

  rm -f "$GLIMMER_MODEL_DIR/oblique-ablation.safetensors"

  local asst_size="~1.9 GB"
  if [[ "$GLIMMER_ASSISTANT_REPO" == "meta-models/Muse-Glimmer-1.5-30B-assistant" ]]; then
    asst_size="~5.5 GB BF16"
  fi
  echo "=== Downloading paired 5-layer DFlash-2 Assistant (${asst_size}) ==="
  echo "  Repo: $GLIMMER_ASSISTANT_REPO -> $GLIMMER_ASSISTANT_DIR"
  local asst_rev_args=()
  if [[ -n "$GLIMMER_ASSISTANT_REVISION" ]]; then
    asst_rev_args=(--revision "$GLIMMER_ASSISTANT_REVISION")
  fi
  _hf_download "$GLIMMER_ASSISTANT_REPO" \
    ${asst_rev_args[@]+"${asst_rev_args[@]}"} \
    --local-dir "$GLIMMER_ASSISTANT_DIR"

  local required_model=(
    "config.json"
    "tokenizer.json"
    "model.safetensors.index.json"
    "model-00001-of-00005.safetensors"
    "model-00002-of-00005.safetensors"
    "model-00003-of-00005.safetensors"
    "model-00004-of-00005.safetensors"
    "model-00005-of-00005.safetensors"
  )
  for f in "${required_model[@]}"; do
    if [[ ! -s "$GLIMMER_MODEL_DIR/$f" ]]; then
      echo "ERROR: Missing or empty required Glimmer file: $GLIMMER_MODEL_DIR/$f" >&2
      exit 1
    fi
  done

  local required_draft=(
    "config.json"
    "model.safetensors"
  )
  for f in "${required_draft[@]}"; do
    if [[ ! -s "$GLIMMER_ASSISTANT_DIR/$f" ]]; then
      echo "ERROR: Missing or empty required DFlash-2 assistant file: $GLIMMER_ASSISTANT_DIR/$f" >&2
      exit 1
    fi
  done
  echo "[OK] Muse Glimmer 1.5 NVFP4 + DFlash-2 assistant verified in $GLIMMER_MODEL_DIR (assistant: $GLIMMER_ASSISTANT_DIR)."
}

case "$MODEL" in
  nano)    download_nano ;;
  glimmer) download_glimmer ;;
  all)     download_nano; echo ""; download_glimmer ;;
esac
