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
* **GB10 OS/hardware health checks (`preflight.sh`):** Review any warnings for R615/R620 `CoherentGPUMemoryMode=numa` (`#389131`), `vm.swappiness` (`<= 10` on UMA), heuristic static chrony `rtcsync` checks (EC clock-latch bug `#391208`), low GPU graphics clock under load, DGX OS 7.6 kernel `7.0.0-1019` / missing `cma=128M` (`>= 128M`) + `kho=off` (`#383926`), THP/2 MiB mTHP (`#1433`), Cortex-X925 P-core detection + `SPARK_CPU_AFFINITY` validation (`SPARK_CPU_AFFINITY=auto`), or multi-day warm-reboot drift (`dgx-spark-playbooks#127`).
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
  * **Default allocator, auto/`greedy` UMA memory, & `--profile dist` native Rust build:** `hyperflare-export.sh` leaves `PYTORCH_CUDA_ALLOC_CONF` unset (matching `ignition/preparation/aot.py`) and explicitly clears ambient systemd `PYTORCH_CUDA_ALLOC_CONF` / unselected `B12X_*` vars via `UnsetEnvironment=`. `FLARE_MEMORY_LIMIT` defaults to empty (auto/`greedy` retaining ~8 GiB host reserve; use `-10G` for a larger relative cushion), and `hyperflare-build.sh` compiles with `--profile dist` + `FLARE_RUSTFLAGS="-C target-cpu=native"`, resolving Cargo's actual `target_directory` and recording the executable in `$FLARE_ROOT/flare-bin.path` (start/preflight scripts prefer `FLARE_BIN` > `flare-bin.path` > `target/dist/flare` > legacy `target/release/flare`).
  * **Allowlisted `b12x` Blackwell export env vars:** Forwarded cleanly through `systemd-run --user` and hashed into canonical core manifests — `B12X_SM120_CONSUMER_PDL=1` (100% lossless SM12x hardware PDL overlap) and `B12X_SM120_DSMEM_SPLIT=1` / `B12X_TC_GEMV_DSMEM_SPLIT=1` (100% lossless DSMEM split-K; 8-CTA selection is conditional on live occupancy/SM partition). (`B12X_TURBO_ATTN=1` is opt-in **NON-LOSSLESS** FP8 MMA paged attention — off by default. Relocate kernel caches via `[paths] kernel_cache` in `~/.config/flare/config.toml`.)
  * **Cortex-X925 P-core pinning (`SPARK_CPU_AFFINITY=auto`):** Enabled by default on `hyperflare-start.sh` and `llama-swap-start.sh` (auto-detects GB10 ARM Cortex-X925 P-cores `0x41/0xd85` so Linux doesn't migrate decode onto slower A725 E-cores; set `SPARK_CPU_AFFINITY=off` to disable or `5-9,15-19` to pin all 10 GB10 P-cores manually).
  * **Reclaim KV-codec SMs (`NVIDIA/hyperflare-inference#1302`):** Build with `HYPERFLARE_PR_NUMBERS=1302 ./scripts/hyperflare-build.sh` (reclaims KV-codec Green-Context SMs depending on driver/CUDA alignment and active partitions: up to 8 SMs on R580/CUDA 13.0 `alignment=8`, or 2 SMs on R595+/CUDA 13.1+ `alignment=2`); `hyperflare-export.sh` automatically passes `--no-gpu-kv-codec` (`FLARE_NO_GPU_KV_CODEC=auto`) and `hyperflare-start.sh` passes `--lossless-kv-compression off`.
  * **Dedicated `C=1` Glimmer or multi-thread HyperFlare (`C=16`):** For dedicated single-stream Glimmer (covers packed token capacities `2..12` at `k=11`), export with `FLARE_MAX_CONCURRENCY=1 FLARE_IMAGE_CONCURRENCY=1 FLARE_SPEC_TOKEN_CAPACITY=12 FLARE_SPEC_GRAPH_BUDGET=16`. For multi-thread serving, export with `FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128` (plus `NANO_PACKED_PREFILL=1 NANO_MIXED_PREFILL=1` on Nano, or `FLARE_SPEC_GRAPH_BUDGET=32` on Glimmer) and start with **either** all matching export env vars **or** `FLARE_CORE_RECORD=<key>` (printed at export finish) plus `FLARE_SCHEDULER_POLICY=throughput` (`hyperflare-start.sh` automatically passes recorded `C>8` concurrency to bypass `flare run`'s silent GB10 `C=8` auto-cap). Measure with `BENCH_CONCURRENCY=8 ./scripts/bench.sh`.
  * Default `FLARE_AUTOTUNE_EFFORT=audit` maximizes decode tok/s (set `FLARE_AUTOTUNE_EFFORT=default` for faster one-time export; `FLARE_LOCK_GPU_CLOCKS=1` is opt-in only and requires root or `NOPASSWD` sudo for `nvidia-smi` — leave `0` if using `sparkgov` or power caps).
  * Nano `OPT1` defaults to `NANO_FLARE_DRAFT_TOKENS=5` (`0..7`, backward-compatible with `MTP_DRAFT_TOKENS`, decoupled from Glimmer; `k=7` captures widths `(1,2,3,4,5,8)` = draft depths `{0,1,2,3,4,7}`, so export `k=5` separately for genuine 5-draft A/B; override runtime depth via `FLARE_SERVE_DRAFT_TOKENS=<k>`, or `0` when exported with `FLARE_INCLUDE_NO_MTP=1`). Glimmer defaults to `GLIMMER_FLARE_DRAFT_TOKENS=11` (`0..15`; each Glimmer export captures `{0, k}` only — inspect via `"$(cat "$HOME/dgx-spark-flare/flare-bin.path")" inspect <core> --json`).
  * `FLARE_LM_HEAD_QUANT=auto` enables bit-exact lossless `--lm-head-quantization bf12` (`#552`). Upstream `main` also includes `#543`, `#631`, `#630`, Mistral 5 persistent decode megakernels (`#746` + `flashinfer#786`; recipe docs describe SM120 dispatch, SM121 serving unqualified), SM121 `gdp_decode` tuning (`flashinfer#847`), `#810` adaptive `W=3`/`W=5`, Glimmer `#788`/`#832`, and `flare doctor` Linux THP preflight (`hyperflare-inference#1433`). `flashinfer#989` does not cover Nano's 512-expert router. After updating recipes, re-export / re-prepare both cores and run `"$(cat "$HOME/dgx-spark-flare/flare-bin.path")" doctor`.
  * Leave `RECIPES_PR_NUMBERS` empty on current `main`. Existing `.env` files that still list `"543 631 630"` keep working: already-merged PRs are skipped as a no-op.
* Opt-in lossless export flags (left unset by default): Nano `NANO_MOE_W2_COMPACT=e4m1` (`#746`/`#786`, 6-bit bit-exact lossless; may increase Nano weight VRAM; `auto`/`e3m1` are lossy 5-bit and blocked), Nano `NANO_MTP_LOCAL_WINDOW=256` (LocalSpark draft-only `-17.96%` KV page size; incompatible with packed/mixed prefill), Nano `NANO_NO_STREAM_OVERLAP=1` (A/B reclaiming the conditional `sm_count//4` overlap SM reservation on TP1), `FLARE_LANGUAGE_MODEL_ONLY=1` (**Glimmer only** — Nano vision tower is not separable upstream; Nano `FLARE_PREFILL_CHUNK_SIZE` must be a multiple of 64 and `>= 3136`), and Glimmer `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`, draft-only; works on default `NVFP4-assistant` or BF16 `GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant`). Note: `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`) is only for FP8/BF16-`lm_head` checkpoints and is rejected on `satellitedown`/Meta NVFP4 (already `W4A16_NVFP4`). **Do NOT use `NANO_DENSE_QUANT=mxfp8` (`#812`) on Nano** — it is **LOSSY** and silently disables both persistent decode megakernels.
* Speed A/B (do not claim a GB10 speedup until measured on the Spark): stop any live server (`./scripts/hyperflare-stop.sh`) before exporting another variant (`hyperflare-export.sh` guards against active engines to prevent UMA OOM). After the server is up, run `MODEL=nano ./scripts/bench.sh` (or `BENCH_CONCURRENCY=8 ./scripts/bench.sh` for multi-thread aggregate tok/s) / `MODEL=glimmer ./scripts/bench.sh`, inspect live acceptance at `http://127.0.0.1:8000/metrics` (`flare_speculative_drafts_total`, `flare_draft_request_rounds_total`, `flare_accepted_draft_tokens_total`), and pass `EXTRA_FLARE_ARGS="--no-scheduler-cost-cache"` for clean A/B comparisons. Serve-time knobs (validated against core metadata before stopping live services): `FLARE_SERVE_MAX_CONCURRENCY` (or per-model `NANO_SERVE_MAX_CONCURRENCY` / `GLIMMER_SERVE_MAX_CONCURRENCY` in `llama-swap-start.sh`), `FLARE_SERVE_DRAFT_TOKENS` (or per-model `NANO_SERVE_DRAFT_TOKENS` / `GLIMMER_SERVE_DRAFT_TOKENS` in `llama-swap-start.sh`), `FLARE_PREFIX_CACHE_MEMORY=8G` (warm host RAM prefix checkpoints; pair with `[server] scheduler_checkpoint_extra_work_fraction = 0.2` in `~/.config/flare/config.toml` for multi-turn chat), `FLARE_MTP_ADAPTIVE_VERIFICATION=auto|1|0`, `FLARE_SCHEDULER_POLICY=balanced|throughput|interactive`, `FLARE_KV_CACHE_EXTEND=off` (`off|auto|<N>k|<N>M`; `ram` requires discrete GPU), and `FLARE_LOSSLESS_KV_COMPRESSION=off` (`cpu|gpu` require configuring a positive offload tier such as `FLARE_PREFIX_CACHE_MEMORY=8G`, and `gpu` requires `FLARE_NO_GPU_KV_CODEC=0`).
* Optional faster non-lossless Nano modes (`--gdp-quantization mxfp8`, with bit-exact BF12 `lm_head` under default `FLARE_LM_HEAD_QUANT=auto`, or original BF16 with `FLARE_LM_HEAD_QUANT=off`): `MODEL=nano FLARE_MODE=OPT2a` (MTP `k=3`) or `FLARE_MODE=OPT3` (MTP `k=7`).
* Glimmer defaults to strict lossless **BF16** KV (`GLIMMER_KV_DTYPE=bf16`, matching `kv_cache_quant_algo: null`; 1M ctx fits in ~13.9 GB on 128 GB Spark). Opt-in 2×-denser FP8 KV: `MODEL=glimmer GLIMMER_KV_DTYPE=fp8`.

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
