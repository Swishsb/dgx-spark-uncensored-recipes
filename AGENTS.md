# Agent Setup Runbook (`AGENTS.md`)

This repository sets up **two uncensored multimodal models** on a **single 128 GB NVIDIA DGX Spark (GB10, `sm_121`)** using **only NVIDIA HyperFlare and Official vLLM Nightly** (sharing the same downloaded weights):

| `MODEL=` | Checkpoint | Disk | Served Model ID | Speculation |
| :--- | :--- | :---: | :--- | :--- |
| **`nano`** *(default)* | `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` *(100% lossless native MXFP4/MXFP8/BF16)* | ~63.3 GB | `nemochonk-nano` | 5-tok MTP default in HyperFlare (`3..7`), 3-tok in vLLM |
| **`glimmer`** | `satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated` *(QAT ModelOpt NVFP4, 0/50 JBB refusals)* + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | ~19.3 GB | `muse-glimmer-1.5` | 5-layer DFlash-2 (11 drafts default / 15 max HyperFlare, 15 drafts vLLM) |

**Two supported engines (never run both at the same time on one Spark):**
1. **NVIDIA HyperFlare (recommended default for fastest single-user speed):** Official upstream `NVIDIA/hyperflare-inference` (`main`) + `local-inference-lab/hyperflare-recipes` (`main`), pure-Rust server, ~8–12s cold boot. One build serves **both** models (`nano` `OPT1` = 100% lossless with native BF12 `lm_head` `#552`, MTP `k=5`, `audit` autotuning, 1M ctx; `glimmer` = native QAT NVFP4 + 50L Vision + 11-tok DFlash-2 + 1M ctx `#654`).
2. **Official vLLM Nightly (`vllm/vllm-openai:nightly`):** Zero manual compilation (~5 min Docker pull). Serves **both** models (`nano` = ~29–35 tok/s lossless / 262K verified ctx; `glimmer` = 50L Vision + Video + 15-tok DFlash-2 + up to 1M ctx).

**Default choice:** Ask the user which model(s) (`nano`, `glimmer`, or `both`) and engine (**HyperFlare** vs **vLLM Nightly**) they want if unspecified. Default to **NVIDIA HyperFlare** (falling back to **vLLM Nightly** if Rust/CUDA 13.2 build tools are unavailable or the user prefers quick Docker setup).

---

## Step 1: Prerequisites & Preflight Check
On a fresh DGX Spark, optionally install missing HyperFlare build headers, `uv`, `hf` CLI, and Rust `>= 1.88` in one idempotent command (skips anything already installed; never touches weights, Docker, or CUDA/drivers):
```bash
./scripts/install-deps.sh
```

Then run preflight (pass `MODEL=all` when setting up both models, or `MODEL=nano` / `MODEL=glimmer`):
```bash
MODEL=all ./scripts/preflight.sh
```
Check the output carefully:
* **RAM:** Must be a **128 GB** DGX Spark (`>= 100 GiB` total RAM). Stop and inform the user if this is a 64 GB machine.
* **Disk space:** Needs **~75 GB** free for `nano`, **~25 GB** for `glimmer`, or **~100 GB** for both (plus ~20 GB if building HyperFlare).
* **Stop conflicting GPU workloads:** Ensure no other large LLM server (`tensorfold`, `llama-server`, `ollama`, `flare`, or another `vllm` container) is holding GPU memory.
* **Driver warning (vLLM):** `vllm/vllm-openai:nightly` (`cu132`) requires **driver R595+** (verified on **620.x / DGX OS 7.6+**). If `preflight.sh` warns the driver is `< 595` (e.g. R580), inform the user that `cudaErrorUnsupportedPtxVersion` will occur unless the driver is updated (note: for `glimmer` only, `IMAGE=vllm/vllm-openai:muse-glimmer-15` uses CUDA 13.0 and works on R580).
* **Headless SSH / `systemd --user` (HyperFlare):** If `preflight.sh` warns `Linger=no`, recommend `sudo loginctl enable-linger "$USER"` so the background HyperFlare service survives SSH disconnect.

## Step 2: Download Model Weights
Ensure `hf` or `huggingface-cli` is installed (`./scripts/install-deps.sh` installs it automatically, or run `uv tool install huggingface-hub`).

Run whichever the user wants:
```bash
MODEL=nano    ./scripts/download.sh   # ~63.3 GB (excludes abliteration_edit.safetensors)
MODEL=glimmer ./scripts/download.sh   # ~19.3 GB (excludes oblique-ablation.safetensors + downloads assistant/)
# Or both at once:
MODEL=all     ./scripts/download.sh
```
Both downloads verify all required shards and config files automatically.

---

## Step 3A: Start NVIDIA HyperFlare (Recommended for Fastest Single-User Speed)
Requires CUDA 13.2 (`nvcc`), Rust (`cargo >= 1.88`), `uv`, native build headers (`build-essential protobuf-compiler cmake ninja-build pkg-config libssl-dev python3-dev liburing-dev`), and `systemd --user`.

```bash
# 1. Build official upstream NVIDIA/hyperflare-inference + hyperflare-recipes main ONCE (~20-30 min, shared for both models)
./scripts/hyperflare-build.sh

# 2. Export the native core(s) you want:
MODEL=nano    ./scripts/hyperflare-export.sh   # default FLARE_MODE=OPT1 = 100% lossless (MTP k=5, audit autotune, auto BF12 lm_head)
MODEL=glimmer ./scripts/hyperflare-export.sh   # official #588 muse_glimmer QAT NVFP4 + 50L Vision + 11-tok DFlash-2

# 3. Start (or switch between) models on port 8000:
MODEL=nano    ./scripts/hyperflare-start.sh    # serves 'nemochonk-nano'
# OR switch to Glimmer anytime (automatically stops Nano first):
MODEL=glimmer ./scripts/hyperflare-start.sh    # serves 'muse-glimmer-1.5'
```
* To stop HyperFlare: `./scripts/hyperflare-stop.sh`
* **Lossless speed tuning (0% quality loss):**
  * Default `FLARE_AUTOTUNE_EFFORT=audit` maximizes decode tok/s (set `FLARE_AUTOTUNE_EFFORT=default` if you want a faster one-time export).
  * Nano `OPT1` defaults to `MTP_DRAFT_TOKENS=5` (override `3..7`; `7` is fastest on code). Glimmer defaults to `GLIMMER_FLARE_DRAFT_TOKENS=11` (up to `15`).
  * `FLARE_LM_HEAD_QUANT=auto` automatically enables bit-exact lossless `--lm-head-quantization bf12` (merged in upstream `main` via `#552`). Zero-copy MTP `[K;V]` absorb (`#543`), Blackwell PDL / gated-norm MXFP8 / single-pass routed norm (`#631`), Mistral 5 conv rollback overlap (`#630`), and Glimmer low-token MLP auto (`#832`) are also merged in `main`. After updating recipes, re-export / re-prepare both cores. `#631` and `#630` kernel measurements were on SM120 (RTX PRO 6000). `#832` live A/B was on SM121 GB10.
  * Leave `RECIPES_PR_NUMBERS` empty on current `main`. Existing `.env` files that still list `"543 631 630"` keep working: already-merged PRs are skipped as a no-op.
* Optional flags (left unset by default): Glimmer `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`) and `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`) change only the draft model, so output stays lossless. Nano `NANO_DENSE_QUANT=mxfp8` (`#812`) is **LOSSY** (quality tradeoff). Default exports leave these unset.
* Speed A/B (do not claim a GB10 speedup until measured on the Spark): after the server is up, run `MODEL=nano ./scripts/bench.sh` or `MODEL=glimmer ./scripts/bench.sh`. Serve-time knobs that need no re-export: `FLARE_SERVE_MAX_CONCURRENCY=1`, `FLARE_MTP_ADAPTIVE_VERIFICATION=1`, `FLARE_SCHEDULER_POLICY=interactive`.
* Optional faster non-lossless Nano modes (`--gdp-quantization mxfp8`, BF16 `lm_head` untouched): `MODEL=nano FLARE_MODE=OPT2a` (MTP `k=3`, 52.5–54 tok/s) or `FLARE_MODE=OPT3` (MTP `k=7`, 54–62 tok/s / 78 peak).
* Optional Glimmer BF16 KV cache (instead of default `fp8`): `MODEL=glimmer GLIMMER_KV_DTYPE=bf16`.

### Optional Step 3A-Swap: Auto-Swap Both HyperFlare Models on `:8000/v1` (`llama-swap`)
If both `nano` and `glimmer` HyperFlare cores are exported and the user wants automatic on-demand switching (~8–10s swap) directly from any OpenAI/Anthropic client dropdown without SSH:
```bash
./scripts/llama-swap-install.sh   # SHA-256 verified official mostlygeek/llama-swap binary
./scripts/llama-swap-start.sh     # generates $FLARE_ROOT/llama-swap.yaml, validates, starts spark-llama-swap.service
```
* Automatically stops any standalone `spark-hyperflare.service` first and enforces mutual exclusion with vLLM / stray GPU processes.
* Advertises both `nemochonk-nano` and `muse-glimmer-1.5` on `:8000/v1` (Web UI at `:8000/ui/`).
* Verify both models auto-swap cleanly: `MODEL=nano ./scripts/verify.sh && MODEL=glimmer ./scripts/verify.sh`.
* To stop: `./scripts/llama-swap-stop.sh`.

## Step 3B: Start Official vLLM Nightly (Fastest 5-Min Docker Alternative)
Requires Docker + NVIDIA CDI (`nvidia.com/gpu=all`, auto-detected) or NVIDIA Container Toolkit (`--gpus all`). Override via `DOCKER_GPU_MODE=auto|cdi|gpus`.

```bash
MODEL=nano    ./scripts/start.sh               # serves 'nemochonk-nano' on :8000/v1
# OR switch to Glimmer anytime (automatically replaces Nano container):
MODEL=glimmer ./scripts/start.sh               # serves 'muse-glimmer-1.5' on :8000/v1
```
* `MODEL=nano` defaults to `--gpu-memory-utilization 0.65 --max-model-len 262144` with 3-token MTP, 30L Pixtral Vision, and Mistral reasoning/tool parsers. (Experimental 1M context: `MODEL=nano GPU_MEMORY_UTILIZATION=0.75 MAX_MODEL_LEN=1048576 ./scripts/start.sh`.)
* `MODEL=glimmer` defaults to `--gpu-memory-utilization 0.70 --max-model-len auto` with 15-token DFlash-2 (`/model/assistant`), 50L Vision + Video, and `muse_glimmer` reasoning/tool parsers.
* To stop vLLM: `./scripts/stop.sh`.

---

## Step 4: Verify Live Serving (Required for Both Engines & Both Models)
Run with the same `MODEL=` that is currently running:
```bash
MODEL=nano    ./scripts/verify.sh
# OR
MODEL=glimmer ./scripts/verify.sh
```
Confirm all checks pass:
1. `/v1/models` advertises the expected model ID (`nemochonk-nano` or `muse-glimmer-1.5`)
2. Reasoning + chat completion succeeds at official sampling and reports measured tokens/second
3. Structured tool calling returns `finish_reason: "tool_calls"` with valid JSON arguments

## Step 5: Client Connection Info
* **Base URL:** `http://<spark-ip>:8000/v1`
* **API Key:** `EMPTY` (or whatever `API_KEY` was configured in `.env`)
* **`nemochonk-nano` client settings:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `max_tokens >= 4096`, `reasoning_effort="high"`.
* **`muse-glimmer-1.5` client settings:** `temperature=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens >= 4096`, `reasoning_effort="high"` (or `"xhigh"`).

## Report Back to the User
When finished, report:
1. Which model(s) were downloaded/exported, which model + engine is currently running, server URL, and model ID
2. Measured `verify.sh` output (reasoning + tool-calling pass + tok/s)
3. Exact 1-command switch command to swap to the other model (`MODEL=nano` ↔ `MODEL=glimmer`)
4. Any driver, build, linger, or memory warnings observed during preflight/setup
