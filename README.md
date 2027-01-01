# Uncensored DGX Spark Serving Recipes: Mistral 5 Nano + Muse Glimmer 1.5

Clean, high-quality serving setup for **two uncensored multimodal flagship models** on a **single 128 GB NVIDIA DGX Spark (GB10, `sm_121`)** — using **only two engines** (**NVIDIA HyperFlare** and **Official vLLM Nightly**) sharing the exact same downloaded weights:

| Model (`MODEL=`) | Checkpoint | Size | Highlights | Model ID |
| :--- | :--- | :---: | :--- | :--- |
| **`nano`** *(default)* | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) | ~63.3 GB | **100% lossless** native MXFP4/MXFP8/BF16, 95B/6.7B active MoE, 30L Pixtral Vision, 1M ctx, 5-tok MTP (`3..7`) | `nemochonk-nano` |
| **`glimmer`** | [`satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated) + [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | ~19.3 GB total | Official **QAT** ModelOpt NVFP4 (4/5 shards byte-identical to Meta; `0/50` JBB refusals, `0.00144` OOD KL), 50L Vision, 5-layer **DFlash-2** (`11..15` drafts) | `muse-glimmer-1.5` |

> **Using a coding agent to set this up?** Point your agent directly at [`AGENTS.md`](AGENTS.md) — it has a complete, step-by-step runbook to install, export, start, verify, and switch between both models on either **NVIDIA HyperFlare** or **vLLM Nightly**.

## Engine Comparison (Shared Weights)

| Engine | Best For | Nano (`MODEL=nano`) | Glimmer 1.5 (`MODEL=glimmer`) | Setup |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA HyperFlare** *(official upstream `main`, pure Rust + FlashInfer `b12x`)* | **Fastest single-user speed**, 8–12s cold boot, unified prefix cache | **`OPT1` lossless target** (native BF12 `lm_head` `#552`, `MTP k=5`, `audit`, 30L Vision, **1M** ctx, ~10–12s boot; upstream/community single-Spark ref ~59–61+ tok/s on code/high-accept prompts — measure on your box) | **Lossless QAT NVFP4 + BF16 KV** + **50L Vision** + **11-tok DFlash-2** + `audit` + **1M** ctx `#654`, ~8s boot (upstream ref ~74–98 tok/s with FP8 KV — measure BF16 vs FP8 on your box) | One-time ~25 min Rust + `uv sync` build (shared for both models) |
| **Official vLLM Nightly** (`vllm/vllm-openai:nightly`) | **Fastest 5-min Docker setup**, multi-user throughput, video input | **~29–35 tok/s** single (**~310** multi), 100% lossless, 30L Vision + **262K** verified ctx | Official DGX Spark recipe (`#75696`), **50L Vision + Video** + **15-tok DFlash-2** + up to **1M** ctx (`auto`) | ~5 min (1-command Docker pull) |

## Requirements
* **Hardware:** 1× **NVIDIA DGX Spark (128 GB unified memory, GB10 / `sm_121`)**.
* **Shared:** Free disk space (**~75 GB** for Nano, **~25 GB** for Glimmer, **~100 GB** for both + ~20 GB if building HyperFlare), Hugging Face CLI (`hf` or `huggingface-cli`), `curl`, `python3`.
* **For NVIDIA HyperFlare:** CUDA 13.2 toolkit (`nvcc`), Rust (`cargo >= 1.88`), [`uv`](https://docs.astral.sh/uv/), native build packages (`build-essential protobuf-compiler cmake ninja-build pkg-config libssl-dev python3-dev liburing-dev`), and `systemd --user` (`sudo loginctl enable-linger "$USER"` for headless SSH persistence).
* **For vLLM Nightly:** Docker + NVIDIA Container Toolkit, driver **R595+** (verified on **DGX OS 7.6 / `620.x`**; R580 fails on `cu132` PTX).

---

## Step 1: Install Prerequisites (Optional), Preflight & Download Weights

```bash
cp .env.example .env              # optional customization
./scripts/install-deps.sh         # optional: installs missing apt headers, uv, hf CLI, Rust >= 1.88
MODEL=all ./scripts/preflight.sh  # checks 128 GB RAM, GB10, driver, disk for both models, tools

# Download one model or both:
MODEL=nano    ./scripts/download.sh   # ~63.3 GB (default if MODEL omitted)
MODEL=glimmer ./scripts/download.sh   # ~19.3 GB (17.4 GB model + 1.9 GB DFlash-2 assistant)
# Or download both at once:
MODEL=all     ./scripts/download.sh
```

---

## Option A: Run with NVIDIA HyperFlare (Recommended for Fastest Single-User Speed)

Build HyperFlare **once** (shared by both models):
```bash
./scripts/hyperflare-build.sh
```

Export whichever model(s) you want:
```bash
MODEL=nano    ./scripts/hyperflare-export.sh   # default FLARE_MODE=OPT1 (100% lossless, MTP k=5, audit autotune, auto BF12 lm_head)
MODEL=glimmer ./scripts/hyperflare-export.sh   # QAT NVFP4 + 50L Vision + 11-tok DFlash-2 (up to 15)
```

Start, verify, or switch between models anytime (1 command — automatically stops the previous HyperFlare service and guards against stray GPU processes):
```bash
# Serve & verify Mistral 5 Nano ('nemochonk-nano' on :8000/v1):
MODEL=nano    ./scripts/hyperflare-start.sh && MODEL=nano    ./scripts/verify.sh

# Switch to & verify Muse Glimmer 1.5 ('muse-glimmer-1.5' on :8000/v1):
MODEL=glimmer ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/verify.sh

# Stop HyperFlare anytime:
./scripts/hyperflare-stop.sh
```

### Optional: Automatic On-Demand Model Swapping (`llama-swap`)
Because HyperFlare cold-boots exported cores in **~8–10 seconds**, you can put [`llama-swap`](https://github.com/mostlygeek/llama-swap) in front of your exported Nano + Glimmer cores on `:8000/v1`:
- `/v1/models` advertises **both** `nemochonk-nano` and `muse-glimmer-1.5` simultaneously (plus a status Web UI at `http://<spark-ip>:8000/ui/`).
- Picking the other model in any chat UI, IDE, or coding agent automatically unloads the active core and boots the requested one in ~8–10s — keeping 100% of the Spark's 128 GB unified memory dedicated to the active model.

```bash
# 1. Install official mostlygeek/llama-swap binary (SHA-256 verified, installs to ~/.local/bin/llama-swap)
./scripts/llama-swap-install.sh

# 2. Generate config from your exported cores & start on :8000/v1 (automatically replaces standalone HyperFlare)
./scripts/llama-swap-start.sh

# 3. Verify BOTH models auto-swap seamlessly through :8000/v1:
MODEL=nano    ./scripts/verify.sh
MODEL=glimmer ./scripts/verify.sh

# Stop llama-swap (and its active child HyperFlare process) anytime:
./scripts/llama-swap-stop.sh
```
*(Configure `LLAMA_SWAP_PRELOAD=nano|glimmer|none` and `LLAMA_SWAP_TTL=<seconds>` in `.env`. Honors `API_KEY` automatically via `0600` systemd `EnvironmentFile` without writing secrets into `llama-swap.yaml`.)*

**Lossless HyperFlare, OS & Multi-Thread speed options (0% quality loss):**
* **Clean export allocator, auto/`greedy` UMA memory, and `--profile dist` native Rust build (default):**
  * `hyperflare-export.sh` does not set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:*` (matching `ignition/preparation/aot.py`'s single-segment capture pool planner) and clears ambient systemd `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_ALLOC_CONF` / `PYTORCH_NO_CUDA_MEMORY_CACHING` and unselected `B12X_*` variables via `UnsetEnvironment=` (piped over stdin so unrelated manager secrets never enter process argv).
  * `FLARE_MEMORY_LIMIT` defaults to **empty** (HyperFlare auto/`greedy`), retaining `helios`'s automatic ~8 GiB host/OS reserve and maximizing KV cache on 119.7 GiB GB10 instead of zeroing `unified_reserve`/`device_headroom` with a hard `110G` cap (use relative reserves like `FLARE_MEMORY_LIMIT=-10G` for extra cushion).
  * `hyperflare-build.sh` compiles `flare-cli` with `--profile dist` (`lto = "thin"`, `codegen-units = 1`, extracting the exact built `flare` executable from Cargo's `compiler-artifact` JSON across `CARGO_TARGET_DIR`/`CARGO_BUILD_TARGET` and recording it in `$FLARE_ROOT/flare-bin.path`) + `RUSTFLAGS="-C target-cpu=native"` (`FLARE_RUSTFLAGS`; set `FLARE_RUSTFLAGS=""` to disable native CPU tuning). Launchers and preflight prefer `FLARE_BIN` > `$FLARE_ROOT/flare-bin.path` > `target/dist/flare` > legacy `target/release/flare`.
* **Allowlisted FlashInfer `b12x` Blackwell export env vars (0% quality loss):** `hyperflare-export.sh` forwards validated `B12X_*` toggles through `systemd-run --user` and hashes them into each core's canonical manifest (omitted when unset so baseline PR #4 and PR #5 cores share identical record hashes):
  * `B12X_SM120_CONSUMER_PDL=1`: 100% lossless SM12x hardware PDL launch overlap on unpromoted `default=False` ops (Glimmer NVFP4 TC GEMV, Nano MXFP8 TC GEMV, Nano DSA indexer/top-k, WO TC GEMV, Stream-K 128×256 prefill; auto-hashed by Ignition AOT cache).
  * `B12X_SM120_DSMEM_SPLIT=1` (and per-op `B12X_TC_GEMV_DSMEM_SPLIT=1`): 100% lossless SM12x DSMEM cluster split-K (8-CTA selection is conditional on live occupancy, SMEM/register budgets, and active SM partitions).
  * *(Opt-in **NON-LOSSLESS**: `B12X_TURBO_ATTN=1` enables FP8 MMA paged attention — off by default; verify KLD/quality before using. To relocate kernel caches, set `[paths] kernel_cache` in `~/.config/flare/config.toml` — Ignition overrides shell cache-directory env vars.)*
* **Automatic Cortex-X925 P-core pinning (`SPARK_CPU_AFFINITY=auto`):** `hyperflare-start.sh` and `llama-swap-start.sh` auto-detect GB10's ARM Cortex-X925 P-cores (`implementer 0x41`, `part 0xd85`) and set systemd `CPUAffinity` so Linux doesn't migrate the decode loop onto slower Cortex-A725 E-cores (set `SPARK_CPU_AFFINITY=off` to disable, or `5-9,15-19` to pin all 10 GB10 X925 P-cores explicitly; A/B on your Spark with `bench.sh`).
* **Reclaim KV-codec SMs on 48-SM GB10 (`NVIDIA/hyperflare-inference#1302`):** Default HyperFlare exports reserve a CUDA Green Context for GPU KV compression (SM count depends on driver/CUDA alignment and active partitions: up to **8 SMs** `40→48` on R580/CUDA 13.0 `alignment=8`, or **2 SMs** `46→48` on R595+/CUDA 13.1+ `alignment=2`). Build with `HYPERFLARE_PR_NUMBERS=1302 ./scripts/hyperflare-build.sh` and `hyperflare-export.sh` automatically enables `--no-gpu-kv-codec` (`FLARE_NO_GPU_KV_CODEC=auto`) while `hyperflare-start.sh` passes `--lossless-kv-compression off`.
* **Dedicated single-stream `C=1` Glimmer export (packed token capacities `2..12` at `k=11`):** Export with `MODEL=glimmer FLARE_MAX_CONCURRENCY=1 FLARE_IMAGE_CONCURRENCY=1 FLARE_SPEC_TOKEN_CAPACITY=12 FLARE_SPEC_GRAPH_BUDGET=16 GLIMMER_FLARE_DRAFT_TOKENS=11 ./scripts/hyperflare-export.sh` (or `FLARE_LANGUAGE_MODEL_ONLY=1` for text-only Glimmer, which omits `--image-concurrency`). Note that `FLARE_SPEC_TOKEN_CAPACITY=12` / `FLARE_SPEC_GRAPH_BUDGET=16` covers packed token capacities `2..12` at speculative width `12` (`k=11`), not 11 independently selectable draft depths — Glimmer captures `{0, k}` only, so export `k=7`, `11`, or `15` separately. Setting `FLARE_IMAGE_CONCURRENCY=1` also saves **96 MiB** (Nano) / **208 MiB** (Glimmer) VRAM since `hf#1320` frees image slots immediately after prefill.
* **Unlock multi-thread serving (`C=16`, bypassing GB10's silent `C=8` cap):** On DGX Spark `unified_dedicated`, omitting `--max-concurrency` on `flare run` auto-caps concurrency at `8`. Export with `FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128` (plus `NANO_PACKED_PREFILL=1 NANO_MIXED_PREFILL=1` on Nano, or `FLARE_SPEC_GRAPH_BUDGET=32` on Glimmer) and start standalone `hyperflare-start.sh` with **either** the exact same export env vars **or** `FLARE_CORE_RECORD=<key>` (for `llama-swap-start.sh`, pass per-model `NANO_CORE_RECORD=<key>` / `GLIMMER_CORE_RECORD=<key>`), plus `FLARE_SCHEDULER_POLICY=throughput` — both launchers automatically pass the recorded `C>8` concurrency to `flare run`! Benchmark multi-thread scaling directly with `BENCH_CONCURRENCY=8 ./scripts/bench.sh`.
* **GB10 OS/Hardware preflight guards (`./scripts/preflight.sh`):** Checks R615/R620 `CoherentGPUMemoryMode=numa` (NVIDIA Forum `#389131`, preventing 22 MB/s load stalls and slow first inference), `vm.swappiness` (`<= 10` on 128 GB UMA), standard chrony config files heuristically for `rtcsync` (one known trigger of the UEFI EC clock latch to 500–850 MHz under load, NVIDIA Forum `#391208`), live GPU graphics clock under load, DGX OS 7.6 kernel `7.0.0-1019` / `cma=128M` (`>= 128M`) + `kho=off` (`#383926`), THP/2 MiB mTHP (`#1433`), Cortex-X925 P-cores + `SPARK_CPU_AFFINITY` validation, and warm-reboot/uptime drift (`dgx-spark-playbooks#127`). Before large exports or cold benchmarks, dropping stale page cache (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`) can also reduce UMA fragmentation.
* **Opt-in GPU clock lock during export (`FLARE_LOCK_GPU_CLOCKS=1`):** Passes `--lock-gpu-clocks` to stabilize autotune timing. Requires root or `NOPASSWD` `sudo` access to `nvidia-smi` (non-root `systemd-run --user` will fail otherwise); leave `0` if using `sparkgov` or power caps.
* **Nano LocalSpark local window (`NANO_MTP_LOCAL_WINDOW=256`) & `--no-stream-overlap` (`NANO_NO_STREAM_OVERLAP=1`):** Opt-in draft-only `--mtp-local-window 256` (`#582/#664/#864/#879`) replaces paged MTP KV & draft DSA indexer scans (`−17.96%` KV page size; incompatible with `NANO_PACKED_PREFILL=1` / `NANO_MIXED_PREFILL=1`). `NANO_NO_STREAM_OVERLAP=1` serializes branches so you can A/B reclaiming the conditional `sm_count // 4` overlap SM reservation (up to `12` SMs on a 48-SM partition at TP1).
* **GB10 UMA Prefix Cache (`FLARE_PREFIX_CACHE_DISK` / `FLARE_LOSSLESS_KV_COMPRESSION=cpu`):** On GB10 unified memory, uncompressed `FLARE_PREFIX_CACHE_MEMORY` with `FLARE_LOSSLESS_KV_COMPRESSION=off` subtracts directly from on-GPU KV capacity to keep a copy in the same 128 GB DRAM (`helios/src/runtime_core/memory.rs:4215`). For net-positive prefix reuse, either pair RAM offload with `FLARE_LOSSLESS_KV_COMPRESSION=cpu` (`ZKV1` 2–3× lossless compression on CPU, 0 GPU SMs) **or** enable persistent NVMe offload (`FLARE_PREFIX_CACHE_DISK=$HOME/dgx-spark-flare/prefix-cache FLARE_PREFIX_CACHE_DISK_LIMIT=100G FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN=30s FLARE_LOSSLESS_KV_COMPRESSION=cpu`), which uses `io_uring` + `O_DIRECT` and survives restarts and `llama-swap` Nano ↔ Glimmer swaps! For heavy multi-turn agentic chats, also consider `scheduler_checkpoint_extra_work_fraction = 0.2` under `[server]` in `~/.config/flare/config.toml`.
* **GB10 Compaction-Proof Prefill (`vm.compact_unevictable_allowed=0` + PR `#1675`) & Complete EC Clock-Latch Fix (`#391208`):** Set `vm.compact_unevictable_allowed=0` and build with `HYPERFLARE_PR_NUMBERS="1302 1675"` to eliminate 3–4× Linux `kcompactd` prefill stalls (measured **4,011 ms → 1,177 ms** 4K TTFT under compaction on GB10, `hyperflare-inference#1671/#1675`). Run `./scripts/preflight.sh` to also verify `initcall_blacklist=efi_rtc_driver_init modprobe.blacklist=acpi_tad`, `kernel.numa_balancing=0`, `Enntity/sparkgov`, persistence mode, and `shmem_enabled` THP.
* **Native C/C++ + Fat LTO + `FLASHINFER_PR_NUMBERS`:** `hyperflare-build.sh` now passes `FLARE_CFLAGS="-mcpu=native" FLARE_CXXFLAGS="-mcpu=native"` (optimizing `selene`'s CPU ZKV1 compressor & `turbojpeg` vision decode for ARMv9.2/X925), supports `FLARE_LTO=fat`, refreshes `flashinfer-python` cleanly even when refs are pinned, and supports `FLASHINFER_PR_NUMBERS` against `local-inference-lab/flashinfer` (e.g. `FLASHINFER_PR_NUMBERS="603 994"` for **5.88×–6.95× faster GB10 BF16 embeddings** + faster `audit` compilation).
* **Glimmer SM121 `M=32` Graph Budget Cliff (`FLARE_SPEC_GRAPH_BUDGET=32`):** Default Glimmer `graph_budget=16` skips the `32`-token bucket at `B=4` (`24 → 48`), colliding with SM121's `_MLP_AUTO_MAX_TOKENS_SM121 = 32` A16/W4A4 crossover and forcing `25..32`-token rounds into `48`-token W4A4 graphs. Export Glimmer with `FLARE_SPEC_GRAPH_BUDGET=32` (100% lossless) and use `FLARE_REUSE_WEIGHTS=1` to iterate rapidly on `B12X_*` / graph flags without re-quantizing weights.
* **SM121 48-SM Multi-Wave DSMEM Cliff & Granular Per-Op Decode PDL:** Restoring all 48 SMs on GB10 (`HYPERFLARE_PR_NUMBERS=1302` `--no-gpu-kv-codec` + `NANO_NO_STREAM_OVERLAP=1`) not only reclaims compute SMs — it keeps `active_sms == 48` so `b12x` unlocks multi-wave automatic DSMEM cluster split-K across all 4 TC-GEMV families (`b12x/_lib/utils/dsmem.py:387`). Prefer granular per-op decode PDL (`B12X_NVFP4_TC_GEMV_PDL=1` on Glimmer; `B12X_MXFP8_TC_GEMV_PDL=1 B12X_DSA_INDEXER_PDL=1 B12X_WARP_HIST_TOPK_PDL=1 B12X_FUSED_FP8_PREFILL=1` on Nano; or `B12X_SM120_CONSUMER_PDL=1 B12X_PREFILL_128X256_PDL=0`) over bare global PDL to avoid large-tile prefill contention.
* **Clean `llama-swap` Proxying + VMM Level-2 Idle Sleep:** `llama-swap-start.sh` now auto-sets per-model `concurrencyLimit` (`max(10, eff_conc)` — fixing llama-swap's silent default-10 HTTP 429 wall on `C=16..64` cores), disables continuous `nvidia-smi --loop 5` polling and 5 MB zstd+CBOR body capture (`captureBuffer: 0`), checks `/health`, strips passthrough client auth when `API_KEY` is set, and auto-bumps `unloadTimeout` when `FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN` is configured. Standalone `hyperflare-start.sh` also supports `FLARE_SLEEP_ON_IDLE=10m` (auto-selecting VMM Level 2 on GB10 UMA so CUDA graphs stay warm), `FLARE_KV_CACHE_LIMIT`, `FLARE_ADVERTISE=0` (`--no-advertise`), ambient `CUDA_DEVICE_MAX_CONNECTIONS` sanitization, and glibc arena trimming (`SPARK_MALLOC_TRIM=1`).
* **Faster one-time export:** `FLARE_AUTOTUNE_EFFORT=default` (default is `audit` for max GB10 tok/s; hashed into its own canonical manifest record so test exports never overwrite `audit` cores).
* **Tune speculative depth & inspect captured graphs (widths vs draft depths):** Nano `OPT1` defaults to `NANO_FLARE_DRAFT_TOKENS=5` (`0..7`, backward-compatible with `MTP_DRAFT_TOKENS`, decoupled from Glimmer). Note that a Nano `k=7` export captures verification widths `(1, 2, 3, 4, 5, 8)` -> draft depths `{0, 1, 2, 3, 4, 7}` (`W = drafts + 1`), so a runtime request for 5 drafts caps at 4 drafts — export `k=5` separately for a genuine 5-vs-7 A/B. Override serve-time drafts with `FLARE_SERVE_DRAFT_TOKENS=<k>` (or `NANO_SERVE_DRAFT_TOKENS` / `GLIMMER_SERVE_DRAFT_TOKENS` in `llama-swap-start.sh`; set `0` with `FLARE_INCLUDE_NO_MTP=1` for a target-only `W=1` baseline). Inspect any core using the launcher's resolved `flare` binary: `"$(bash -c 'source ./scripts/common.sh && _resolve_flare_bin')" inspect <core.safetensors> --graphs --json | jq '{depths: .speculation.captured_draft_depths, ordinary: [.ranks[0].execution_graphs[] | select(.kind=="decode" and (.speculation_enabled != true)) | .name]}'` (note: `--graphs` or `--all` is required to include `ranks[0].execution_graphs`, where ordinary zero-draft graphs appear).
* **Live acceptance telemetry & clean A/B benchmarking:** HyperFlare exposes Prometheus metrics at `http://127.0.0.1:8000/metrics` (`flare_speculative_drafts_total`, `flare_draft_request_rounds_total`, `flare_accepted_draft_tokens_total`, `flare_free_kv_tokens`, `flare_cached_kv_pages`) — inspect accepted tokens per draft round directly during A/B runs, and pass `EXTRA_FLARE_ARGS="--no-scheduler-cost-cache"` when comparing exports so stale scheduler cost caches don't skew measurements.
* **Latest lossless kernels already merged into `main`:** Bit-exact lossless BF12 `lm_head` (`#552`), lossless MXFP4 CSF scales (`#638`), 1M Glimmer context (`#654`), zero-copy `[K;V]` MTP absorb (`#543`), Blackwell PDL / single-pass routed norm (`#631`), Mistral 5 conv rollback overlap (`#630`), Mistral 5 persistent decode megakernels (`#746` + `flashinfer#786`; recipe docs describe the dispatch on **SM120**, and SM121 serving of that path is unqualified), SM121 `gdp_decode` tuning (`flashinfer#847`), adaptive MTP widths `W=3`/`W=5` (`#810`), Glimmer decoder fusions (`#788`, measured on **2× GB10 TP2**), Glimmer low-token W4A16 MLP (`#832`), Glimmer draft-body NVFP4 (`#807`), and `flare doctor` Linux THP host preflight (`hyperflare-inference#1433`). `flashinfer#989` enables SM121 DSMEM router defaults only for `64..256` experts; Nano uses **512** experts, so that router change does not apply to this Nano recipe. After updating recipes, **re-export / re-prepare both cores**.
* **Existing `.env` files that still list `RECIPES_PR_NUMBERS="543 631 630"` keep working:** already-merged PRs are skipped as a no-op. Leave `RECIPES_PR_NUMBERS` empty on current `main`.
* **Opt-in 100% lossless export flags (left unset by default):**
  * **Nano `NANO_MOE_W2_COMPACT=e4m1` (`#746` + `flashinfer#786`):** 6-bit **bit-exact lossless** K-major `W2_T` with dynamic `clamped_relu2` sparsity skip (supersedes CSF). Upstream notes that `e4m1` can **increase** weight VRAM on Nano, whose MoE layers average only `2.09%` statically dead W2 columns. `auto`/`e3m1` are **lossy 5-bit** on Nano and intentionally rejected by `hyperflare-export.sh`. The published Nano `0.00000` KLD and tok/s figures are from a combined SM120 RTX PRO 6000 stack, not an isolated GB10 A/B.
  * **Glimmer `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`):** Draft-only NVFP4 conv quantization (isolated 10-conv round **533.8 → 382.7 µs**, **−28.3%**, **SM121 GB10** against TP2-sharded BF16; at **TP1** drops 221.5 → 62.3 MB, saving **−159.2 MB** VRAM) and online MSE-NVFP4 for `GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant` (higher DFlash-2 acceptance at 0 extra device weight bytes). Target verification stays on the untouched checkpoint head.
  * *(Note: `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`) only applies to FP8/BF16-`lm_head` checkpoints; default `satellitedown` / Meta NVFP4 already has a `W4A16_NVFP4` `lm_head`, so `#805` is redundant and rejected upstream.)*
* **Glimmer KV precision (`GLIMMER_KV_DTYPE=bf16` default):** Defaults to strict lossless **BF16** KV (matching `kv_cache_quant_algo: null` in the checkpoint; 1M context uses ~13.9 GB on 128 GB Spark). Opt-in 2×-denser FP8 KV: `MODEL=glimmer GLIMMER_KV_DTYPE=fp8`.
* **Optional LOSSY Nano modes (not default — NOT recommended on Nano):**
  * **Do NOT use `NANO_DENSE_QUANT=mxfp8` (`#812`) on Nano:** besides being lossy, it saves only ~130 MiB while silently **disabling** both Mistral 5 persistent decode megakernels (`PreparedMistral5RoutedLocal` and `PreparedMistral5Finish`).
  * `FLARE_MODE=OPT2a` (`k=3`) / `OPT3` (`k=7`, `--gdp-quantization mxfp8`, with bit-exact BF12 `lm_head` under default `FLARE_LM_HEAD_QUANT=auto`, or original BF16 with `FLARE_LM_HEAD_QUANT=off`) are lossy GDP modes kept opt-in only.

### Speed A/B on this Spark

This repo does **not** claim a new GB10 tok/s number. Measure on the Spark with `scripts/bench.sh` after the server is up, check live acceptance via `curl -s http://127.0.0.1:8000/metrics | grep -E 'speculative_drafts|draft_request_rounds|accepted_draft_tokens'`, and run `"$(bash -c 'source ./scripts/common.sh && _resolve_flare_bin')" doctor` (`#1433`) to verify Linux Transparent Hugepages (THP). Base-page fallback can cut mapped-host bandwidth; on 64 KiB-page ARM64 kernels the fallback page size is 64 KiB. Always stop any running server (`./scripts/hyperflare-stop.sh`) before exporting another core (`hyperflare-export.sh` enforces this automatically to prevent UMA OOM).

```bash
# 1. Rebuild (--profile dist + -C target-cpu=native) + check host THP + re-export both cores on latest main:
./scripts/hyperflare-build.sh
"$(bash -c 'source ./scripts/common.sh && _resolve_flare_bin')" doctor
./scripts/hyperflare-stop.sh
MODEL=nano    ./scripts/hyperflare-export.sh
MODEL=glimmer ./scripts/hyperflare-export.sh
MODEL=nano    ./scripts/hyperflare-start.sh && MODEL=nano    ./scripts/bench.sh
MODEL=glimmer ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh

# 2. Lossless A/B knobs (stop server before each new export; add FLARE_REUSE_WEIGHTS=1 for fast re-exports; repeat matching export env vars on start or pass FLARE_CORE_RECORD=<key>):
# Granular SM121 decode PDL + Glimmer M=32 graph budget fix (100% lossless; avoids large-tile prefill PDL contention):
./scripts/hyperflare-stop.sh && MODEL=glimmer FLARE_SPEC_GRAPH_BUDGET=32 B12X_NVFP4_TC_GEMV_PDL=1 B12X_WO_TC_GEMV_PDL=1 B12X_SM120_DSMEM_SPLIT=1 ./scripts/hyperflare-export.sh
MODEL=glimmer FLARE_SPEC_GRAPH_BUDGET=32 B12X_NVFP4_TC_GEMV_PDL=1 B12X_WO_TC_GEMV_PDL=1 B12X_SM120_DSMEM_SPLIT=1 ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh
# Nano granular decode PDL + SM121 4-head DSA fused FP8 512/1024 prefill (100% lossless):
./scripts/hyperflare-stop.sh && MODEL=nano B12X_MXFP8_TC_GEMV_PDL=1 B12X_DSA_INDEXER_PDL=1 B12X_WARP_HIST_TOPK_PDL=1 B12X_FUSED_FP8_PREFILL=1 ./scripts/hyperflare-export.sh
MODEL=nano B12X_MXFP8_TC_GEMV_PDL=1 B12X_DSA_INDEXER_PDL=1 B12X_WARP_HIST_TOPK_PDL=1 B12X_FUSED_FP8_PREFILL=1 ./scripts/hyperflare-start.sh && MODEL=nano ./scripts/bench.sh
# Dedicated C=1 Glimmer export (packed capacities 2..12 at k=11; requires FLARE_IMAGE_CONCURRENCY=1 or FLARE_LANGUAGE_MODEL_ONLY=1):
./scripts/hyperflare-stop.sh && MODEL=glimmer FLARE_MAX_CONCURRENCY=1 FLARE_IMAGE_CONCURRENCY=1 FLARE_SPEC_TOKEN_CAPACITY=12 FLARE_SPEC_GRAPH_BUDGET=16 B12X_NVFP4_TC_GEMV_PDL=1 ./scripts/hyperflare-export.sh
MODEL=glimmer FLARE_MAX_CONCURRENCY=1 FLARE_IMAGE_CONCURRENCY=1 FLARE_SPEC_TOKEN_CAPACITY=12 FLARE_SPEC_GRAPH_BUDGET=16 B12X_NVFP4_TC_GEMV_PDL=1 ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh
# Nano bit-exact lossless compact-sparse MoE (#746/#786):
./scripts/hyperflare-stop.sh && MODEL=nano NANO_MOE_W2_COMPACT=e4m1 ./scripts/hyperflare-export.sh
MODEL=nano NANO_MOE_W2_COMPACT=e4m1 ./scripts/hyperflare-start.sh && MODEL=nano ./scripts/bench.sh
# Nano MTP depth k=7 (captures depths {0,1,2,3,4,7}; export k=5 separately for genuine 5-draft A/B):
./scripts/hyperflare-stop.sh && MODEL=nano NANO_FLARE_DRAFT_TOKENS=7 ./scripts/hyperflare-export.sh
MODEL=nano NANO_FLARE_DRAFT_TOKENS=7 ./scripts/hyperflare-start.sh && MODEL=nano ./scripts/bench.sh
# Glimmer draft-body NVFP4 (#807) on current NVFP4 assistant:
./scripts/hyperflare-stop.sh && MODEL=glimmer GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-export.sh
MODEL=glimmer GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh
# Glimmer draft-body NVFP4 (#807) + higher-acceptance BF16 assistant (stored separately in assistant-bf16/):
MODEL=glimmer GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant ./scripts/download.sh
./scripts/hyperflare-stop.sh && MODEL=glimmer GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-export.sh
MODEL=glimmer GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh

# 3. Curated GB10 Lossless Upstream PR Stack + Multi-thread Export + Persistent NVMe Prefix Cache + 4K Prefill Bench:
#    Host once: echo 'vm.compact_unevictable_allowed=0' | sudo tee /etc/sysctl.d/90-flare.conf && sudo sysctl -p /etc/sysctl.d/90-flare.conf
HYPERFLARE_PR_NUMBERS="1302 1675 1434 1569 1216" FLASHINFER_PR_NUMBERS="603 994" RECIPES_PR_NUMBERS="403 783 839" FLARE_LTO=fat ./scripts/hyperflare-build.sh
./scripts/hyperflare-stop.sh
MODEL=nano FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128 NANO_FLARE_DRAFT_TOKENS=7 NANO_PACKED_PREFILL=1 NANO_MIXED_PREFILL=1 ./scripts/hyperflare-export.sh
MODEL=glimmer FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128 FLARE_SPEC_GRAPH_BUDGET=32 GLIMMER_FLARE_DRAFT_TOKENS=15 GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-export.sh

MODEL=nano FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128 NANO_FLARE_DRAFT_TOKENS=7 NANO_PACKED_PREFILL=1 NANO_MIXED_PREFILL=1 FLARE_SCHEDULER_POLICY=throughput FLARE_PREFIX_CACHE_DISK="$HOME/dgx-spark-flare/prefix-cache" FLARE_PREFIX_CACHE_DISK_LIMIT=100G FLARE_PREFIX_CACHE_DRAIN_ON_SHUTDOWN=30s FLARE_LOSSLESS_KV_COMPRESSION=cpu ./scripts/hyperflare-start.sh
MODEL=nano BENCH_PROMPT_TOKENS=4096 ./scripts/bench.sh
MODEL=nano BENCH_CONCURRENCY=8 ./scripts/bench.sh

MODEL=glimmer FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128 FLARE_SPEC_GRAPH_BUDGET=32 GLIMMER_FLARE_DRAFT_TOKENS=15 GLIMMER_DRAFT_BODY_QUANT=nvfp4 FLARE_SCHEDULER_POLICY=throughput ./scripts/hyperflare-start.sh
MODEL=glimmer BENCH_CONCURRENCY=8 ./scripts/bench.sh
```

| Rank | Candidate | Lossless? | Source measurement (hardware) | Exact change |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Rebuild (`--profile dist` + `-C target-cpu=native`) + clean allocator + auto/`greedy` UMA + re-export `main` (`#630`, `#810`, `#832`, `flashinfer#847`) + `flare doctor` (`#1433`) | **Yes (0-bit)** | Removes `max_split_size_mb:48` capture-pool fragmentation & `110G` reserve-zeroing cap; builds `flare` with thin LTO + native GB10 ARM64 codegen. `flashinfer#847` on **SM121 GB10**: 40-layer `B=1,W=1` decode **332.2 → 331.0 µs** (**−0.4%**); warm `B=1,W=4` verify **302.12 → 281.05 µs** (**−7.0%**). `#832`: Glimmer C=1 round **89.57 → 88.19 ms** TP1 (**SM121 GB10**). `#630`: conv rollback **3.08×** (**SM120**). `#746`/`#786` persistent megakernels were measured on **SM120 RTX PRO 6000**; GB10 A/B is pending. | `./scripts/hyperflare-build.sh`, `flare doctor`, then re-export both models |
| 2 | Blackwell `B12X_SM120_CONSUMER_PDL=1` + `B12X_SM120_DSMEM_SPLIT=1` + Dedicated `C=1` Glimmer (`FLARE_MAX_CONCURRENCY=1`, `FLARE_IMAGE_CONCURRENCY=1`, `FLARE_SPEC_TOKEN_CAPACITY=12`) | **Yes (0-bit)** | `B12X_SM120_CONSUMER_PDL=1` unlocks hardware PDL launch overlap on unpromoted SM12x ops (Glimmer NVFP4 TC GEMV, Nano MXFP8 TC GEMV, DSA indexer, WO TC GEMV, Stream-K prefill); `B12X_SM120_DSMEM_SPLIT=1` enables 8-CTA clusters when live occupancy/SM partition allows; dedicated `C=1` Glimmer covers packed token capacities `2..12` at `k=11`. GB10 A/B pending. | Export with `B12X_SM120_CONSUMER_PDL=1 B12X_SM120_DSMEM_SPLIT=1` (and `C=1` vars on Glimmer) |
| 3 | Nano `NANO_MOE_W2_COMPACT=e4m1` (`#746` + `flashinfer#786`) | **Yes (6-bit bit-exact)** | SM120/SM121 resident export flag. Nano may use **more** weight VRAM. Published Nano KLD/tok/s are combined-stack **SM120** numbers. GB10 TP1 A/B pending. `auto`/`e3m1` are lossy and blocked. | `MODEL=nano NANO_MOE_W2_COMPACT=e4m1 ./scripts/hyperflare-export.sh` |
| 4 | Nano MTP depth `7` (`#810` adaptive `W=3`/`W=5`) | **Yes (exact verify)** | Default is `k=5`; exporting at `7` records widths `(1,2,3,4,5,8)` (draft depths `{0,1,2,3,4,7}`; export `k=5` separately to compare 5 vs 7 drafts). `#810` live telemetry was **2× GB10 TP2 Flash**, not this single Spark. | `MODEL=nano NANO_FLARE_DRAFT_TOKENS=7 ./scripts/hyperflare-export.sh` |
| 5 | Glimmer `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`), optionally with BF16 `meta-models/Muse-Glimmer-1.5-30B-assistant` | **Yes (draft only)** | Isolated 10-conv round **533.8 → 382.7 µs** (**−28.3%**, **SM121 GB10** vs TP2-sharded BF16; at TP1 saves **−159.2 MB** VRAM); BF16 assistant raises DFlash-2 acceptance (`All-6 E_t1 6.61 → 6.73`, `Prose 5.71 → 5.85`) at 0 extra device weight bytes. | `MODEL=glimmer GLIMMER_DRAFT_BODY_QUANT=nvfp4 ./scripts/hyperflare-export.sh` (add `GLIMMER_ASSISTANT_REPO=meta-models/Muse-Glimmer-1.5-30B-assistant` after downloading it) |
| 6 | Glimmer DFlash-2 drafts `7` vs `11` vs `15` & Serve-time knobs (`FLARE_SERVE_MAX_CONCURRENCY`, `FLARE_SERVE_DRAFT_TOKENS`, `FLARE_PREFIX_CACHE_DISK` / `FLARE_PREFIX_CACHE_MEMORY=8G` + `FLARE_LOSSLESS_KV_COMPRESSION=cpu`, `FLARE_MTP_ADAPTIVE_VERIFICATION=auto\|1\|0`, `FLARE_SCHEDULER_POLICY=interactive\|throughput`) | **Yes** | Glimmer captures `{0, k}` per export (max 15, default 11; export `7`/`11`/`15` separately). Serve-time knobs need no re-export and are validated against core metadata before stopping live services (`auto` keeps adaptive-on; `0`/`off` A/Bs fixed max-width; `interactive` uses a 50 ms TTFT target; `throughput` maximizes `C=4..16` aggregate tok/s). | `GLIMMER_FLARE_DRAFT_TOKENS=15` (export) or serve-time env vars + `./scripts/hyperflare-start.sh` |
| 7 | Reclaim KV-codec SMs (`HYPERFLARE_PR_NUMBERS=1302`, `--no-gpu-kv-codec`) + Cortex-X925 P-core pinning (`SPARK_CPU_AFFINITY=auto`) + R615/R620 `CoherentGPUMemoryMode=numa` | **Yes (0-bit)** | `#1302` reclaims KV-codec Green-Context SMs depending on driver/CUDA alignment and active partitions (up to **8 SMs** `40→48` on R580/CUDA 13.0 `alignment=8`, or **2 SMs** `46→48` on R595+/CUDA 13.1+ `alignment=2`); upstream `#1302` cited `+5.6% C=1 / +6.3% C=4` on R580 with EXL3-3.16bpw + MXFP8-GDP (not these lossless checkpoints). P-core pinning avoids A725 E-core migrations; `CoherentGPUMemoryMode=numa` avoids R615/R620 load stalls (`#389131`). | `HYPERFLARE_PR_NUMBERS=1302 ./scripts/hyperflare-build.sh` then re-export (`SPARK_CPU_AFFINITY=auto` is default on start; check `preflight.sh` for `numa`) |
| 8 | Multi-thread HyperFlare (`FLARE_MAX_CONCURRENCY=16`, `FLARE_SPEC_TOKEN_CAPACITY=128`, Nano `NANO_PACKED_PREFILL=1` + `NANO_MIXED_PREFILL=1`, Glimmer `FLARE_SPEC_GRAPH_BUDGET=32`, `FLARE_SCHEDULER_POLICY=throughput`) | **Yes (0-bit)** | Amortizes dense/shared weights across concurrent streams and bypasses `flare run`'s silent GB10 `C=8` auto-cap automatically when exported `C>8`. Repeat export selectors on start or pass `FLARE_CORE_RECORD=<key>` (or per-model `NANO_CORE_RECORD` / `GLIMMER_CORE_RECORD` in `llama-swap-start.sh`). Measure aggregate scaling on your Spark with `BENCH_CONCURRENCY=8`. | Export with `FLARE_MAX_CONCURRENCY=16 FLARE_SPEC_TOKEN_CAPACITY=128`, start with matching vars or `FLARE_CORE_RECORD=<key>`, and measure with `BENCH_CONCURRENCY=8 ./scripts/bench.sh` |

Other documented knobs: `GLIMMER_KV_DTYPE=fp8` (opt-in 2×-denser FP8 KV; default is strict lossless `bf16`), `NANO_MTP_LOCAL_WINDOW=256` (LocalSpark draft-only `-17.96%` KV page size; incompatible with packed/mixed prefill; pair with `NANO_MTP_OVERLAY` to preserve long-context acceptance), `NANO_NO_STREAM_OVERLAP=1` (A/B reclaiming the conditional `sm_count//4` overlap SM reservation on TP1), `FLARE_INCLUDE_NO_MTP=1` (capture ordinary `W=1` graphs so `FLARE_SERVE_DRAFT_TOKENS=0` works for target-only baselines), `FLARE_LOSSLESS_KV_COMPRESSION=off` (default, keeps GPU KV codec off 48-SM GB10; set `cpu` when enabling `FLARE_PREFIX_CACHE_MEMORY` or `FLARE_PREFIX_CACHE_DISK`), `FLARE_KV_CACHE_EXTEND=off` (`off|auto|<N>k|<N>M`; `ram` requires discrete GPU), `FLARE_PREFIX_CACHE_DISK` / `FLARE_PREFIX_CACHE_MEMORY=8G` (on GB10 UMA, pair RAM offload with `FLARE_LOSSLESS_KV_COMPRESSION=cpu` or use NVMe `FLARE_PREFIX_CACHE_DISK`), `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`, only for FP8/BF16-`lm_head` checkpoints — rejected on default `satellitedown` NVFP4), `FLARE_LANGUAGE_MODEL_ONLY=1` (**Glimmer only** — Nano vision tower is not separable upstream), `FLARE_PREFILL_CHUNK_SIZE` (multiple of 64; Nano requires `>= 3136`), `FLARE_CORE_RECORD` / `NANO_CORE_RECORD` / `GLIMMER_CORE_RECORD` (select exported cores directly without repeating export env vars), opt-in non-lossless `B12X_TURBO_ATTN=1` (FP8 MMA paged attention — verify KLD), vLLM `MTP_TOKENS=5`, `VLLM_MAX_NUM_BATCHED_TOKENS=16384`, and `VLLM_LINEAR_BACKEND=marlin` (passes `--linear-backend` on `vllm:nightly`, replacing the removed `VLLM_NVFP4_GEMM_BACKEND` env var; NVIDIA forum Marlin A/B **42.6 → 50.0 tok/s** on GB10 with Nemotron-3-Nano NVFP4, not these checkpoints). Open / unqualified upstream items such as recipes `#884` (Nano DFlash2-v12; exact target verify, though the cited `+24.8%` 2× GB10 measurement was on a stacked `--gdp-quantization mxfp8` branch), `#913` (fused short-conv prefill), `#783` (eager BF12 CSR validation before graph capture), and `#626` (draft-only FP8 MTP KV) are **not** enabled by default (you can test them via `RECIPES_PR_NUMBERS` once rebased upstream).

---

## Option B: Run with Official vLLM Nightly (Fastest 5-Min Docker Setup)

Start, verify, or switch between models anytime (1 command — automatically replaces the previous vLLM container):
```bash
# Serve & verify Mistral 5 Nano ('nemochonk-nano' on :8000/v1):
MODEL=nano    ./scripts/start.sh && MODEL=nano    ./scripts/verify.sh

# Switch to & verify Muse Glimmer 1.5 ('muse-glimmer-1.5' on :8000/v1):
MODEL=glimmer ./scripts/start.sh && MODEL=glimmer ./scripts/verify.sh

# Stop vLLM anytime:
./scripts/stop.sh
```

*(Optional Docker Compose: stop HyperFlare and any prior Compose service first with `./scripts/hyperflare-stop.sh && docker compose --profile glimmer down`, then run `docker compose up -d` for Nano or `docker compose --profile glimmer up -d vllm-glimmer` for Glimmer. The shell scripts enforce mutual exclusion automatically.)*

---

## Recommended Client & Sampling Settings

Both engines expose the same OpenAI-compatible API at `http://<spark-ip>:8000/v1`:

* **Mistral 5 Nano (`nemochonk-nano`):** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"`, `max_tokens >= 4096`.
* **Muse Glimmer 1.5 (`muse-glimmer-1.5`):** `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort="high"` *(or `"xhigh"`)*, `max_tokens >= 4096`.

## Updating to Latest Upstream Engines (Keeps Downloaded Weights)
Both HyperFlare and vLLM push frequent SM121 / GB10 fixes. To update without re-downloading model weights:
```bash
# Update NVIDIA HyperFlare + hyperflare-recipes + FlashInfer main.
# Re-export / re-prepare both cores after updating so they pick up merged kernel changes:
./scripts/hyperflare-build.sh
MODEL=nano    ./scripts/hyperflare-export.sh   # and/or MODEL=glimmer ./scripts/hyperflare-export.sh

# Update Official vLLM Nightly (scripts/start.sh pulls nightly automatically by default):
MODEL=nano    ./scripts/start.sh               # or MODEL=glimmer ./scripts/start.sh
```

## Security Note
By default, both engines bind `0.0.0.0:8000` with no authentication for easy home-LAN use. On shared or untrusted networks, set a strong `API_KEY` in `.env` (honored by HyperFlare, vLLM, and Docker Compose) or bind `HOST=127.0.0.1` and access over SSH tunnel / Tailscale.

## Troubleshooting
* **vLLM `cudaErrorUnsupportedPtxVersion`:** Driver is `< 595` (R580 fails on `cu132` PTX). Update DGX OS / driver to **R595+ (verified 620.x)** — or for Muse Glimmer 1.5 only, vLLM also publishes a CUDA 13.0 image `IMAGE=vllm/vllm-openai:muse-glimmer-15`.
* **HyperFlare stops when you close SSH:** Enable user lingering once: `sudo loginctl enable-linger "$USER"`.
* **Why are `abliteration_edit.safetensors` / `oblique-ablation.safetensors` excluded?** Both abliterations are already baked into the weight shards; those small files are researcher metadata that can confuse engines scanning `*.safetensors`.

## Credits & Licenses
* **This setup repository:** MIT License ([`LICENSE`](LICENSE)). Contains only orchestration scripts and documentation — no model weights or proprietary engine code are redistributed here.
* **Mistral 5 Nano base model:** [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) & NVIDIA (*Mistral 5 Ecosystem Open-Weight License*).
* **Mistral 5 Nano uncensored checkpoint:** [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (*Mistral 5 Ecosystem Open-Weight License*).
* **Muse Glimmer 1.5 base model & DFlash-2 assistant:** [Meta Superintelligence Labs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) & [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (*Apache 2.0*).
* **Muse Glimmer 1.5 NVFP4 abliterated checkpoint:** [`satellitedown`](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated) (*Apache 2.0*).
* **NVIDIA HyperFlare, recipes & FlashInfer `b12x`:** [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference), [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), and Flare community contributors (*Apache 2.0*). Single-Spark `OPT1`/`OPT2a`/`OPT3` tuning presets and reference speed benchmarks inspired by [`sxuff/mistral5-nano-single-spark`](https://github.com/sxuff/mistral5-nano-single-spark) (whose optimizations were subsequently merged upstream).
* **vLLM Nightly & DGX Spark serving recipes:** [vLLM Project](https://github.com/vllm-project/vllm) and contributors (*Apache 2.0*).
* **On-demand model swapping proxy:** [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (*MIT License*).
