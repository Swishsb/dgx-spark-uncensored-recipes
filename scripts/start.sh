#!/usr/bin/env bash
# Start Official vLLM Nightly (Docker) for MODEL=nano (default) or MODEL=glimmer.
# Switching models automatically replaces the running vLLM container.
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [[ "$MODEL" == "all" ]]; then
  echo "ERROR: Start one model at a time: MODEL=nano ./scripts/start.sh  or  MODEL=glimmer ./scripts/start.sh" >&2
  exit 1
fi

# Enforce mutual exclusion with all other GPU engines on shared 128 GB unified memory.
_assert_no_other_engines vllm

# Validate all vLLM/Docker configuration BEFORE pulling images or stopping any running container.
case "$PULL_IMAGE" in
  0|1) ;;
  *)
    echo "ERROR: Invalid PULL_IMAGE='$PULL_IMAGE' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
case "$TEXT_ONLY" in
  0|1) ;;
  *)
    echo "ERROR: Invalid TEXT_ONLY='$TEXT_ONLY' (expected 0 or 1)." >&2
    exit 1
    ;;
esac
DOCKER_GPU_ARGS=()
case "$DOCKER_GPU_MODE" in
  cdi)
    DOCKER_GPU_ARGS=(--device=nvidia.com/gpu=all)
    ;;
  gpus)
    DOCKER_GPU_ARGS=(--gpus all)
    ;;
  auto)
    if (command -v nvidia-ctk >/dev/null 2>&1 && nvidia-ctk cdi list 2>/dev/null | grep -q "nvidia.com/gpu=all") || [[ -f /etc/cdi/nvidia.yaml || -f /var/run/cdi/nvidia.yaml ]]; then
      DOCKER_GPU_ARGS=(--device=nvidia.com/gpu=all)
    else
      DOCKER_GPU_ARGS=(--gpus all)
    fi
    ;;
  *)
    echo "ERROR: Unknown DOCKER_GPU_MODE='$DOCKER_GPU_MODE' (expected auto, cdi, or gpus)." >&2
    exit 1
    ;;
esac
if [[ -n "$VLLM_LINEAR_BACKEND" ]]; then
  case "$VLLM_LINEAR_BACKEND" in
    auto|marlin|humming|cutlass|flashinfer_cutlass|flashinfer_cutedsl|flashinfer_b12x|b12x) ;;
    *)
      echo "ERROR: Unknown VLLM_LINEAR_BACKEND='$VLLM_LINEAR_BACKEND' (expected auto, marlin, humming, cutlass, flashinfer_cutlass, flashinfer_cutedsl, flashinfer_b12x, or b12x)." >&2
      exit 1
      ;;
  esac
fi
if [[ -n "$VLLM_MAX_NUM_BATCHED_TOKENS" ]]; then
  if ! _uint_in_range "$VLLM_MAX_NUM_BATCHED_TOKENS" 1 1048576; then
    echo "ERROR: Invalid VLLM_MAX_NUM_BATCHED_TOKENS='$VLLM_MAX_NUM_BATCHED_TOKENS' (expected canonical integer 1..1048576)." >&2
    exit 1
  fi
fi

VLLM_ARGS=()
DOCKER_VOLUME_ARGS=(-v "$MODEL_DIR":/model:ro)
SUMMARY_CFG=""

if [[ "$MODEL" == "nano" ]]; then
  if ! _uint_in_range "$MTP_TOKENS" 0 15; then
    echo "ERROR: Invalid MTP_TOKENS='$MTP_TOKENS' (expected canonical integer 0..15)." >&2
    exit 1
  fi
  if [[ ! -f "$NANO_MODEL_DIR/params.json" || ! -f "$NANO_MODEL_DIR/tekken.json" ]]; then
    echo "ERROR: Mistral 5 Nano checkpoint not found in $NANO_MODEL_DIR." >&2
    echo "Run: MODEL=nano ./scripts/download.sh" >&2
    exit 1
  fi

  VLLM_ARGS=(
    /model
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --tokenizer-mode mistral
    --config-format mistral
    --tensor-parallel-size 1
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --max-model-len "$MAX_MODEL_LEN"
    --enable-auto-tool-choice
    --tool-call-parser mistral
    --reasoning-parser mistral
  )
  if (( MTP_TOKENS > 0 )); then
    VLLM_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
  fi
  if [[ "$TEXT_ONLY" == "1" ]]; then
    VLLM_ARGS+=(--language-model-only)
  fi
  if [[ -n "$VLLM_MAX_NUM_BATCHED_TOKENS" ]]; then
    VLLM_ARGS+=(--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
  fi
  SUMMARY_CFG="ctx=$MAX_MODEL_LEN, GMU=$GPU_MEMORY_UTILIZATION, MTP=$MTP_TOKENS, TEXT_ONLY=$TEXT_ONLY, batched=${VLLM_MAX_NUM_BATCHED_TOKENS:-default}"

elif [[ "$MODEL" == "glimmer" ]]; then
  if ! _uint_in_range "$GLIMMER_DFLASH_TOKENS" 0 31; then
    echo "ERROR: Invalid GLIMMER_DFLASH_TOKENS='$GLIMMER_DFLASH_TOKENS' (expected canonical integer 0..31)." >&2
    exit 1
  fi
  if ! _uint_in_range "$GLIMMER_MAX_NUM_SEQS" 1 4096; then
    echo "ERROR: Invalid GLIMMER_MAX_NUM_SEQS='$GLIMMER_MAX_NUM_SEQS' (expected canonical integer 1..4096)." >&2
    exit 1
  fi
  if [[ ! -f "$GLIMMER_MODEL_DIR/config.json" || ! -f "$GLIMMER_MODEL_DIR/model.safetensors.index.json" ]]; then
    echo "ERROR: Muse Glimmer 1.5 checkpoint not found in $GLIMMER_MODEL_DIR." >&2
    echo "Run: MODEL=glimmer ./scripts/download.sh" >&2
    exit 1
  fi

  VLLM_ARGS=(
    /model
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --generation-config auto
    --tensor-parallel-size 1
    --gpu-memory-utilization "$GLIMMER_GPU_MEMORY_UTILIZATION"
    --max-model-len "$GLIMMER_MAX_MODEL_LEN"
    --enable-auto-tool-choice
    --tool-call-parser muse_glimmer
    --reasoning-parser muse_glimmer
  )
  if (( GLIMMER_DFLASH_TOKENS > 0 )); then
    if [[ ! -f "$GLIMMER_ASSISTANT_DIR/config.json" || ! -f "$GLIMMER_ASSISTANT_DIR/model.safetensors" ]]; then
      echo "ERROR: DFlash-2 assistant not found in $GLIMMER_ASSISTANT_DIR." >&2
      echo "Run: MODEL=glimmer GLIMMER_ASSISTANT_REPO=$GLIMMER_ASSISTANT_REPO ./scripts/download.sh  (or set GLIMMER_DFLASH_TOKENS=0)." >&2
      exit 1
    fi
    DOCKER_VOLUME_ARGS+=(-v "$GLIMMER_ASSISTANT_DIR":/assistant:ro)
    VLLM_ARGS+=(
      --max-num-seqs "$GLIMMER_MAX_NUM_SEQS"
      --speculative-config "{\"method\":\"dflash\",\"model\":\"/assistant\",\"num_speculative_tokens\":${GLIMMER_DFLASH_TOKENS}}"
    )
  fi
  if [[ "$TEXT_ONLY" == "1" ]]; then
    VLLM_ARGS+=(--language-model-only)
  fi
  if [[ -n "$VLLM_MAX_NUM_BATCHED_TOKENS" ]]; then
    VLLM_ARGS+=(--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
  fi
  SUMMARY_CFG="ctx=$GLIMMER_MAX_MODEL_LEN, GMU=$GLIMMER_GPU_MEMORY_UTILIZATION, DFlash2=$GLIMMER_DFLASH_TOKENS, TEXT_ONLY=$TEXT_ONLY, batched=${VLLM_MAX_NUM_BATCHED_TOKENS:-default}"
fi
if [[ -n "$VLLM_LINEAR_BACKEND" ]]; then
  VLLM_ARGS+=(--linear-backend "$VLLM_LINEAR_BACKEND")
  SUMMARY_CFG="${SUMMARY_CFG}, linear_backend=${VLLM_LINEAR_BACKEND}"
fi

if [[ "$PULL_IMAGE" == "1" ]]; then
  echo "Pulling $IMAGE..."
  docker pull "$IMAGE"
fi

# Stop any previous vLLM container (including legacy names) for 1-command model switching
for cname in "$CONTAINER_NAME" "nemochonk-nano-vllm" "spark-vllm-glimmer"; do
  if docker inspect "$cname" >/dev/null 2>&1; then
    echo "Stopping existing container $cname..."
    docker rm -f "$cname" >/dev/null
  fi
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

DOCKER_ENV_ARGS=(-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
if [[ -n "$API_KEY" ]]; then
  # Pass variable name only so Docker inherits VLLM_API_KEY from environment without exposing API_KEY in argv.
  DOCKER_ENV_ARGS+=(-e VLLM_API_KEY)
fi

echo "Starting $CONTAINER_NAME ($IMAGE)..."
echo "  Model:   $MODEL ($MODEL_DIR -> $SERVED_MODEL_NAME)"
echo "  Listen:  http://${HOST}:${PORT}/v1"
echo "  Config:  $SUMMARY_CFG (gpu=${DOCKER_GPU_ARGS[*]}, restart=$DOCKER_RESTART_POLICY)"

VLLM_API_KEY="$API_KEY" docker run -d \
  --name "$CONTAINER_NAME" \
  --restart "$DOCKER_RESTART_POLICY" \
  "${DOCKER_GPU_ARGS[@]}" \
  --ipc=host \
  --network host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  "${DOCKER_ENV_ARGS[@]}" \
  "${DOCKER_VOLUME_ARGS[@]}" \
  "$IMAGE" \
  "${VLLM_ARGS[@]}" >/dev/null

echo "Waiting for vLLM health endpoint on http://${PROBE_HOST}:${PORT}/health (usually 60–180s)..."
MAX_WAIT=360
ELAPSED=0
while (( ELAPSED < MAX_WAIT )); do
  if ! docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null | grep -qx "true"; then
    echo "ERROR: Container $CONTAINER_NAME exited during startup. Last 60 log lines:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 5 "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1; then
    echo "[OK] vLLM is ready at http://${PROBE_HOST}:${PORT}/v1 (model: ${SERVED_MODEL_NAME}) in ${ELAPSED}s!"
    echo "Follow logs with: docker logs -f $CONTAINER_NAME"
    exit 0
  fi
  sleep 3
  ELAPSED=$((ELAPSED + 3))
done

echo "ERROR: Timed out after ${MAX_WAIT}s waiting for /health. Check logs: docker logs -f $CONTAINER_NAME" >&2
exit 1
