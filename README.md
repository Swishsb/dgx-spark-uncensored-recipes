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
| **NVIDIA HyperFlare** *(official upstream `main`, pure Rust + FlashInfer `b12x`)* | **Fastest single-user speed**, 8–12s cold boot, unified prefix cache | **59–61+ tok/s** (`OPT1`, **100% lossless**, native BF12 `lm_head` `#552`, `MTP k=5`, `audit`, 30L Vision, **1M** ctx, 10–12s boot) | **74–98 tok/s** (native QAT NVFP4 + **50L Vision** + **11-tok DFlash-2** + `audit` + **1M** ctx `#654`, 8s boot) | One-time ~25 min Rust + `uv sync` build (shared for both models) |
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

**Lossless HyperFlare speed options (0% quality loss):**
* **Faster one-time export:** `FLARE_AUTOTUNE_EFFORT=default` (default is `audit` for max GB10 tok/s).
* **Tune speculative depth:** Nano `OPT1` defaults to `MTP_DRAFT_TOKENS=5` (`7` is fastest on code; export at `7` to test `3`/`5`/`7` at start without re-exporting). Glimmer defaults to `GLIMMER_FLARE_DRAFT_TOKENS=11` (up to `15`).
* **Bit-exact lossless BF12 `lm_head` (`#552`), 1M Glimmer context (`#654`), zero-copy `[K;V]` MTP absorb (`#543`), Blackwell PDL / gated-norm MXFP8 / single-pass routed norm (`#631`), Mistral 5 conv rollback overlap (`#630`), Glimmer draft NVFP4 flags (`#805`/`#807`), and Glimmer low-token MLP auto (`#832`) are merged in `main`:** `FLARE_LM_HEAD_QUANT=auto` automatically enables `--lm-head-quantization bf12` (`-25%` `lm_head` bandwidth, 0-bit loss) on pure upstream `main`, and Glimmer defaults to full **1M** (`1,048,576`) context out of the box. After updating recipes, **re-export / re-prepare both cores**. `#631` kernel measurements were on SM120 (RTX PRO 6000). `#630` kernel measurements were on SM120 (RTX PRO 6000). `#832` live serving A/B was on SM121 GB10 TP1/TP2.
* **Existing `.env` files that still list `RECIPES_PR_NUMBERS="543 631 630"` keep working:** already-merged PRs are skipped as a no-op. Leave `RECIPES_PR_NUMBERS` empty on current `main`.
* **Optional flags (left unset by default):** Muse Glimmer `GLIMMER_DRAFT_HEAD_QUANT=nvfp4` (`#805`) and `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807`) change only the draft model, so verified output stays lossless. Mistral 5 `NANO_DENSE_QUANT=mxfp8` (`#812`) quantizes BF16 dense projections and is **LOSSY**. Default exports leave all three unset.
* **Optional non-lossless Nano modes** (`--gdp-quantization mxfp8`, untouched BF16 `lm_head`): `MODEL=nano FLARE_MODE=OPT2a` (MTP `k=3`) or `OPT3` (MTP `k=7`).

### Speed A/B on this Spark

This repo does **not** claim a new GB10 tok/s number. Measure on the Spark with `scripts/bench.sh` after the server is up. Source-hardware numbers for candidate knobs are listed below; they are not Spark measurements from this PR.

```bash
# Baseline (current lossless defaults), after export + start:
MODEL=nano    ./scripts/hyperflare-start.sh && MODEL=nano    ./scripts/bench.sh
MODEL=glimmer ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh

# Example A/B knobs (re-export when the knob is an export flag):
MODEL=nano    MTP_DRAFT_TOKENS=7 ./scripts/hyperflare-start.sh && MODEL=nano ./scripts/bench.sh
MODEL=glimmer GLIMMER_DRAFT_HEAD_QUANT=nvfp4 ./scripts/hyperflare-export.sh && MODEL=glimmer ./scripts/hyperflare-start.sh && MODEL=glimmer ./scripts/bench.sh
```

| Rank | Candidate | Lossless? | Source measurement (hardware) | Exact change |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Rebuild + re-export current `main` (includes merged `#630`, `#832`, SM121 autotune pruning) | Yes | `#630`: conv snapshot **4.00×** / rollback **3.08×** at Nano TP1 `w=4` batch 1 (SM120 RTX PRO 6000). `#832`: Glimmer C=1 round **89.57 → 88.19 ms** TP1 (SM121 GB10). | `./scripts/hyperflare-build.sh` then re-export both models |
| 2 | Nano MTP depth `3` / `5` / `7` | Yes (same target verify) | Repo default is `k=5`; `k=7` is documented as fastest on code. Isolated GB10 MTP-7 serving in recipes `#543` reported `40.69–51.87 tok/s` greedy C=1 on GB10 with a different export stack. | `MODEL=nano MTP_DRAFT_TOKENS=7 ./scripts/hyperflare-start.sh` (export at `7` first if the core was captured at `5`) |
| 3 | Glimmer DFlash-2 drafts `11` vs `15` | Yes | Official Glimmer recipe max is 15; this repo defaults HyperFlare to 11. | `MODEL=glimmer GLIMMER_FLARE_DRAFT_TOKENS=15 ./scripts/hyperflare-export.sh` then start + bench |
| 4 | Glimmer draft-head NVFP4 (`#805`) | Yes (draft only) | Isolated lm_head projection **3,136.5 → 1,802.0 µs** (`1.74×`) on **SM121 GB10**. Combined `#804+#805+#806+#807` C=1 prose **45.49 → 51.15 tok/s** on **2× GB10 TP2**, not a single-Spark isolated result. | `MODEL=glimmer GLIMMER_DRAFT_HEAD_QUANT=nvfp4 ./scripts/hyperflare-export.sh` |
| 5 | Serve-time `FLARE_SERVE_MAX_CONCURRENCY=1`, `FLARE_MTP_ADAPTIVE_VERIFICATION=1`, `FLARE_SCHEDULER_POLICY=interactive` | Yes | Flare docs: concurrency is a load-time reduction within captured graphs; `interactive` uses a 50 ms TTFT target. No Spark A/B in this PR. | Set in `.env` or CLI, then `./scripts/hyperflare-start.sh` (no re-export) |

Other documented knobs: `GLIMMER_DRAFT_BODY_QUANT=nvfp4` (`#807` isolated 10-conv round **533.8 → 382.7 µs** on SM121 GB10), `FLARE_LANGUAGE_MODEL_ONLY=1`, `FLARE_PREFILL_CHUNK_SIZE`, vLLM `MTP_TOKENS=5`, `VLLM_MAX_NUM_BATCHED_TOKENS=16384`, and `VLLM_NVFP4_GEMM_BACKEND=marlin` (NVIDIA forum Marlin A/B **42.6 → 50.0 tok/s** on GB10 with Nemotron-3-Nano NVFP4, not these checkpoints). Open / unqualified items such as recipes `#913` fused short-conv prefill and `#884` Nano DFlash2 are **not** wired in.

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
