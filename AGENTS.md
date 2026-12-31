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
* **GB10 OS/hardware health checks (`preflight.sh`):** Review any warnings for `vm.compact_unevictable_allowed=0` (`hyperflare-inference#1671/#1675`, cuts 4K TTFT under `kcompactd` 4,011 → 1,177 ms), `initcall_blacklist=efi_rtc_driver_init modprobe.blacklist=acpi_tad` + chrony `rtcsync` / `systemd-timesyncd` (EC clock-latch bug `#391208`), `kernel.numa_balancing=0`, `vm.zone_reclaim_mode=0`, `transparent_hugepage/shmem_enabled` (`eos/src/unix.rs:510`), R615/R620 `CoherentGPUMemoryMode=numa` (`#389131`), `vm.swappiness` (`<= 10` on UMA), `vm.max_map_count`, low GPU graphics clock under load, persistence mode, `Enntity/sparkgov` tip, DGX OS 7.6 kernel `7.0.0-1019` / missing `cma=128M` (`>= 128M`) + `kho=off` (`#383926`), THP/2 MiB mTHP (`#1433`), Cortex-X925 P-core detection + `SPARK_CPU_AFFINITY` validation (`SPARK_CPU_AFFINITY=auto`), or multi-day warm-reboot drift (`dgx-spark-playbooks#127`).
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
  * **Default allocator, auto/`greedy` UMA memory, arch-aware native build & `local-inference-lab/flashinfer` PRs:** `hyperflare-export.sh` leaves `PYTORCH_CUDA_ALLOC_CONF` unset (matching `ignition/preparation/aot.py`), escapes kernel `isolcpus` during export (`SPARK_EXPORT_CPU_AFFINITY=auto`), trims glibc per-thread arenas (`SPARK_MALLOC_TRIM=1`), and clears ambient systemd `PYTORCH_*` and unselected `B12X_*` vars via `UnsetEnvironment=` (piped over stdin). `FLARE_MEMORY_LIMIT` defaults to empty (auto/`greedy` retaining ~8 GiB host reserve; use `-10G` for extra cushion). `hyperflare-build.sh` compiles with `--profile dist` + `FLARE_RUSTFLAGS="-C target-cpu=native"` + arch-aware `FLARE_CFLAGS`/`FLARE_CXXFLAGS` (`-mcpu=native` on ARM64/GB10, `-march=native` on x86_64) + `FLARE_LTO=thin|fat` (never `panic=abort`), records the exact built `flare` executable in `$FLARE_ROOT/flare-bin.path`, refreshes `flashinfer-python` cleanly even when `HYPERFLARE_PR_NUMBERS` is set, and supports `FLASHINFER_REF`/`FLASHINFER_PR_NUMBERS` against `local-inference-lab/flashinfer` (e.g. `FLASHINFER_PR_NUMBERS="603 994"` for 5.9–7× faster GB10 BF16 embeddings + faster `audit` compiles).
  * **Granular SM121 `b12x` allowlist (18 vars, 0% quality loss):** Forwarded cleanly through `systemd-run --user` and hashed into canonical core manifests (omitted when unset so baseline manifest hashes stay byte-identical across layers) — prefer granular per-op decode PDL (`B12X_NVFP4_TC_GEMV_PDL=1`, `B12X_WO_TC_GEMV_PDL=1`, `B12X_BF16_GEMV_PDL=1`, `B12X_SPEC_FUSE_PDL=1` on Glimmer; `B12X_MXFP8_TC_GEMV_PDL=1`, `B12X_DSA_INDEXER_PDL=1`, `B12X_WARP_HIST_TOPK_PDL=1`, `B12X_FUSED_FP8_PREFILL=1` on Nano; or `B12X_SM120_CONSUMER_PDL=1 B12X_PREFILL_128X256_PDL=0 B12X_SITU_MOE_PDL=0`) plus `B12X_SM120_DSMEM_SPLIT=1` / `B12X_TC_GEMV_DSMEM_SPLIT=1` (full 48 SMs via `#1302` + `NANO_NO_STREAM_OVERLAP=1` unlocks multi-wave auto DSMEM), `B12X_DENSE_ATOM_24`, and `B12X_PAGED_DECODE_GRAPH_{,MIN_}CHUNK_PAGES`. (`B12X_TURBO_ATTN=1` is opt-in **NON-LOSSLESS** FP8 MMA paged attention — off by default. Relocate kernel caches via `[paths] kernel_cache` in `~/.config/flare/config.toml`.)
  * **Cortex-X925 P-core pinning, `CUDA_DEVICE_MAX_CONNECTIONS` sanitization & glibc arena trim:** `hyperflare-start.sh` and `llama-swap-start.sh` default to `SPARK_CPU_AFFINITY=auto` (pins GB10 X925 P-cores `0x41/0xd85`), `UnsetEnvironment=CUDA_DEVICE_MAX_CONNECTIONS`, `SPARK_MALLOC_TRIM=1` (`MALLOC_ARENA_MAX=4`, 64 KiB mmap/trim thresholds), and `FLARE_ADVERTISE=0` (`--no-advertise` when supported).
  * **Reclaim KV-codec SMs & curated GB10 upstream PR stack:** Build with `HYPERFLARE_PR_NUMBERS="1302 1675 1434 1569 1216" FLASHINFER_PR_NUMBERS="603 994" RECIPES_PR_NUMBERS="403 783 839" FLARE_LTO=fat ./scripts/hyperflare-build.sh` (`#1302` adds `--no-gpu-kv-codec`, `#1675` adds `mlockall` compaction fix). `hyperflare-export.sh` automatically enables `--no-gpu-kv-codec` (`FLARE_NO_GPU_KV_CODEC=auto`) while launchers pass `--lossless-kv-compression off`.
  * **Multi-thread HyperFlare (`C=16`) & Glimmer SM121 `M=32` graph budget cliff:** Export with `FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128` (plus `NANO_PACKED_PREFILL=1 NANO_MIXED_PREFILL=1` on Nano, or `FLARE_SPEC_GRAPH_BUDGET=32` on Glimmer — fixes default `budget=16` skipping the `32`-token bucket across SM121's `M=32` A16/W4A4 crossover at `C >= 4`) and start standalone `hyperflare-start.sh` with **either** matching export env vars **or** `FLARE_CORE_RECORD=<key>` (use per-model `NANO_CORE_RECORD=<key>` / `GLIMMER_CORE_RECORD=<key>` with `llama-swap-start.sh`) plus `FLARE_SCHEDULER_POLICY=throughput` (both launchers auto-pass recorded `C>8` concurrency to bypass GB10's silent `C=8` auto-cap). Fast A/B re-exports: `FLARE_REUSE_WEIGHTS=1`, `FLARE_COMPILE_WORKERS`, `FLARE_EXPORT_NO_ADAPTIVE_VERIFICATION=1`, `NANO_MTP_OVERLAY`. Measure with `BENCH_CONCURRENCY=8 ./scripts/bench.sh` or `BENCH_PROMPT_TOKENS=4096 ./scripts/bench.sh`.
  * Default `FLARE_AUTOTUNE_EFFORT=audit` maximizes decode tok/s (set `FLARE_AUTOTUNE_EFFORT=default` for faster one-time export; `FLARE_LOCK_GPU_CLOCKS=1` is opt-in only and requires root or `NOPASSWD` sudo for `nvidia-smi` — leave `0` if using `sparkgov` or power caps).
  * Nano `OPT1` defaults to `NANO_FLARE_DRAFT_TOKENS=5` (`0..7`, backward-compatible with `MTP_DRAFT_TOKENS`; `k=7` captures widths `(1,2,3,4,5,8)` = draft depths `{0,1,2,3,4,7}`, so export `k=5` separately for a genuine 5-draft run; set `FLARE_INCLUDE_NO_MTP=1` to also capture `W=1` graphs for `FLARE_SERVE_DRAFT_TOKENS=0`). Glimmer defaults to `GLIMMER_FLARE_DRAFT_TOKENS=11` (`0..15`; captures `{0, k}` only; `0` uses `--no-mtp` without assistant download; dedicated `C=1` export uses `FLARE_MAX_CONCURRENCY=1 FLARE_IMAGE_CONCURRENCY=1 FLARE_SPEC_TOKEN_CAPACITY=12 FLARE_SPEC_GRAPH_BUDGET=16`, covering packed capacities `2..12` at `k=11`).
  * `FLARE_LM_HEAD_QUANT=auto` enables bit-exact lossless `--lm-head-quantization bf12` (`#552`). Upstream `main` also includes `#543`, `#631`, `#630`, Mistral 5 persistent decode megakernels (`#746` + `flashinfer#786`; recipe docs describe SM120 dispatch, SM121 serving unqualified), SM121 `gdp_decode` tuning (`flashinfer#847`), `#810` adaptive `W=3`/`W=5`, Glimmer `#788`/`#832`, and `flare doctor` Linux THP preflight (`hyperflare-inference#1433`). `flashinfer#989` does not cover Nano's 512-expert router. After updating recipes, re-export / re-prepare both cores and run `"$(bash -c 'source ./scripts/common.sh && _resolve_flare_bin')" doctor`.
  * Leave `RECIPES_PR_NUMBERS` empty on current `main`. Existing `.env` files that still list `"543 631 630"` keep working: already-merged PRs are skipped as a no-op.
* Opt-in lossless export flags (left unset by default): Nano `NANO_MOE_W2_COMPACT=e4m1` (`#746`/`#786`, 6-bit bit-exact lossless; may increase Nano weight VRAM; `auto`/`e3m1` are lossy 5-bit and blocked), Nano `NANO_MTP_LOCAL_WINDOW=256` (LocalSpark draft-only `-17.96%` KV page size; incompatible with packed/mixed prefill), Nano `NANO_NO_STREAM_OVERLAP=1` (A/B reclaiming conditional `sm_count//4` overlap SMs on TP1), `FLARE_LANGUAGE_MODEL_ONLY=1` (**Glimmer only** — Nano vision is not separable upstream; Nano `FLARE_PREFILL_CHUNK_SIZE` must be a multiple of 64 and `>= 3136`), and Glimmer `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`, draft-only; works on default `NVFP4-assistant` or BF16 `GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant`). Note: `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`) is only for FP8/BF16-`lm_head` checkpoints and is rejected on `satellitedown`/Meta NVFP4 (already `W4A16_NVFP4`). **Do NOT use `NANO_DENSE_QUANT=mxfp8` (`#812`) on Nano** — it is **LOSSY** AND silently disables persistent decode megakernels.
* Speed A/B (do not claim a GB10 speedup until measured on the Spark): stop any live server (`./scripts/hyperflare-stop.sh`) before exporting another variant (`hyperflare-export.sh` guards against active engines to prevent UMA OOM). After the server is up, run `MODEL=nano ./scripts/bench.sh` (HTTP/1.1 keep-alive pooled; use `BENCH_CONCURRENCY=8` for multi-thread aggregate tok/s or `BENCH_PROMPT_TOKENS=4096` for long-prefill/compaction testing) / `MODEL=glimmer ./scripts/bench.sh` and check live acceptance via `http://127.0.0.1:8000/metrics`. Serve-time knobs that need no re-export (validated against core metadata before stopping live services): `FLARE_SERVE_MAX_CONCURRENCY` / `NANO_SERVE_MAX_CONCURRENCY` / `GLIMMER_SERVE_MAX_CONCURRENCY`, `FLARE_SERVE_DRAFT_TOKENS` / `NANO_SERVE_DRAFT_TOKENS` / `GLIMMER_SERVE_DRAFT_TOKENS`, `FLARE_PREFIX_CACHE_DISK` (`io_uring` + `O_DIRECT` NVMe; preferred on GB10 UMA, with `FLARE_PREFIX_CACHE_DISK_LIMIT`, `FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN=30s`, `FLARE_PREFIX_CACHE_MAX_AGE=24h`), `FLARE_PREFIX_CACHE_MEMORY=8G` (pair with `FLARE_LOSSLESS_KV_COMPRESSION=cpu` on GB10 UMA so uncompressed RAM offload does not subtract from on-GPU KV), `FLARE_KV_CACHE_LIMIT`, `FLARE_SLEEP_ON_IDLE=10m` (auto-selects VMM Level 2 on GB10 UMA) + `FLARE_WAKE_ON_REQUEST`, `FLARE_MTP_ADAPTIVE_VERIFICATION=auto|1|0`, `FLARE_SCHEDULER_POLICY=balanced|throughput|interactive`, `FLARE_KV_CACHE_EXTEND=off` (`off|auto|<N>k|<N>M`; `ram` requires discrete GPU), and `FLARE_LOSSLESS_KV_COMPRESSION=off` (`cpu|gpu` require a positive offload tier such as `FLARE_PREFIX_CACHE_DISK` or `FLARE_PREFIX_CACHE_MEMORY=8G`, and `gpu` requires `FLARE_NO_GPU_KV_CODEC=0`).
* Optional faster non-lossless Nano modes (`--gdp-quantization mxfp8`, with bit-exact BF12 `lm_head` under default `FLARE_LM_HEAD_QUANT=auto`, or original BF16 with `FLARE_LM_HEAD_QUANT=off`): `MODEL=nano FLARE_MODE=OPT2a` (MTP `k=3`) or `FLARE_MODE=OPT3` (MTP `k=7`).
* Glimmer defaults to strict lossless **BF16** KV (`GLIMMER_KV_DTYPE=bf16`, matching `kv_cache_quant_algo: null`; 1M ctx fits in ~13.9 GB on 128 GB Spark). Opt-in 2×-denser FP8 KV: `MODEL=glimmer GLIMMER_KV_DTYPE=fp8`.

### Optional Step 3A-Swap: Auto-Swap Both HyperFlare Models on `:8000/v1` (`llama-swap`)
If both `nano` and `glimmer` HyperFlare cores are exported and the user wants automatic on-demand switching (~8–10s swap) directly from any OpenAI/Anthropic client dropdown without SSH:
```bash
./scripts/llama-swap-install.sh   # SHA-256 verified official mostlygeek/llama-swap binary
./scripts/llama-swap-start.sh     # generates $FLARE_ROOT/llama-swap.yaml, validates, starts spark-llama-swap.service
```
* Automatically stops any standalone `spark-hyperflare.service` first and enforces mutual exclusion with vLLM / stray GPU processes.
* Auto-sets per-model `concurrencyLimit: max(10, eff_conc)` (fixing `llama-swap`'s silent default-10 HTTP 429 cap on `C=16..64` cores), disables continuous `nvidia-smi --loop 5` polling (`performance.disabled: true`), disables 5 MB zstd+CBOR body capture (`captureBuffer: 0`), checks `/health`, strips passthrough auth when `API_KEY` is set (`disablePassthroughAuth: true`), and auto-bumps `unloadTimeout` when `FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN` is configured.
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
