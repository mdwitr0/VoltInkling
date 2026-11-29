<div align="center">

<h1>VoltInkling</h1>

<p><b>Lossless Inkling-2-Mini serving stack for 2× NVIDIA RTX 3090 (Ampere <code>sm_86</code>, PCIe 4.0 x8, no NVLink).</b></p>

<p>
<a href="https://mdwit.dev/anthropic/?lang=ru"><img alt="ANTHROPIC | SHIT COMPANY" src="https://mdwit.dev/anthropic-shit-company.svg"></a>
<a href="https://github.com/mdwitr0/VoltInkling/actions/workflows/checks.yml"><img alt="checks" src="https://github.com/mdwitr0/VoltInkling/actions/workflows/checks.yml/badge.svg"></a>
<a href="https://github.com/vllm-project/vllm/pull/70678"><img alt="vLLM PR #70678" src="https://img.shields.io/badge/vLLM-PR%20%2370678-5C3EE8"></a>
<img alt="Ampere sm_86" src="https://img.shields.io/badge/CUDA-Ampere%20sm__86-76B900?logo=nvidia&logoColor=white">
<a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/github/license/mdwitr0/VoltInkling"></a>
<a href="https://github.com/mdwitr0/VoltInkling/stargazers"><img alt="stars" src="https://img.shields.io/github/stars/mdwitr0/VoltInkling?style=flat"></a>
</p>

</div>

Runs the **original NVFP4 / MXFP8 weights** (no GPTQ/GGUF requantization loss) with **pure BF16 KV cache up to ~493K tokens** (via `VLLM_SCONV_TAIL=1`) or **1M+ tokens with software FP8 E4M3 KV**, **DSpark `k=7` speculative decoding** with per-row **INT8 folded Markov head**, empirical **Humming v3 SM86 MoE tuning**, and custom `sm_86` CUDA/Triton kernels on top of `vllm/vllm-openai:inkling-2-mini`.

- **Upstream vLLM PR:** [vllm-project/vllm#70678](https://github.com/vllm-project/vllm/pull/70678) (*Fuse greedy DSpark Markov argmax and avoid full-vocab TP all-gather*)
- **vLLM fork branch:** [mdwitr0/vllm (`perf/inkling2-dspark-tp-argmax`)](https://github.com/mdwitr0/vllm/tree/perf/inkling2-dspark-tp-argmax)

## Which config to pick?

| Goal | `.env` overrides | KV Capacity | What you get |
|---|---|---:|---|
| **Default (lossless BF16, max prefill)** | `KV_DTYPE=bfloat16`, `MAX_LEN=262144`, `MAX_BATCHED=4096` | **414K (BF16)** | **334.4 tok/s** code, **438.5 tok/s** quote, **8,325 tok/s** 16K prefill, **187.7 tok/s** 128K code |
| **Long BF16 context (~493K)** | `KV_DTYPE=bfloat16`, `MAX_LEN=458752`, `MAX_BATCHED=2048` | **493K (BF16)** | **335.4 tok/s** code, ~493K pure BF16 KV on 2×3090 |
| **500K–1M context (FP8 KV)** | `KV_DTYPE=fp8`, `MAX_LEN=524288`, `MAX_SEQS=1` | **573K+ (FP8)** | **442.6 tok/s** quote, **198.1 tok/s** 256K NIAH, 3/3 needles |
| **Multi-agent (2–4 streams)** | `KV_DTYPE=bfloat16`, `MAX_LEN=204800`, `MAX_SEQS=4` | **414K (BF16)** | Dynamic `SPEC_SCHED` (`k=7/4/2/1`) keeps multi-stream throughput high |

---

## Benchmarks (2× RTX 3090, PCIe 4.0 x8, no NVLink, `c=1`)

Measured on dual RTX 3090 (300 W power cap, locked `1500–1800 MHz`, [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock)), `TP=2`, `DSpark k=7 greedy`, `temperature=0`, original lossless NVFP4/MXFP8 weights, 0% prefix cache on cold depth tests:

### Lossless BF16 KV (`MAX_BATCHED=4096`, `413,765` KV tokens)

| Workload | Prompt | Output | Prefill / TTFT | Decode Speed |
|---|---:|---:|---:|---:|
| **Go Code Generation** (`code`) | 60 tok | 1,200 tok | 0.08 s (warm) | **334.4 tok/s** |
| **Long Quote / Verbatim** (`quote`) | 4,713 tok | 4,000 tok | 0.04 s (warm) | **438.5 tok/s** |
| **16K Go Code** (cold) | 16,399 tok | 768 tok | **8,226 tok/s** (1.99 s) | **228.6 tok/s** |
| **16K English Prose** (cold) | 16,380 tok | 768 tok | **8,325 tok/s** (1.97 s) | **172.9 tok/s** |
| **128K Go Code** (cold) | 131,427 tok | 768 tok | **6,281 tok/s** (20.92 s) | **187.7 tok/s** |
| **128K English Prose** (cold) | 131,768 tok | 768 tok | **6,484 tok/s** (20.32 s) | **141.3 tok/s** |
| **200K Go Code** (cold) | 205,457 tok | 768 tok | **5,666 tok/s** (36.26 s) | **157.8 tok/s** |
| **200K English Prose** (cold) | 205,978 tok | 768 tok | **5,484 tok/s** (37.56 s) | **135.6 tok/s** |

### Software FP8 KV (`KV_DTYPE=fp8`, `573K+` KV tokens, up to 459K cold)

| Context Depth | Task | Prefill (tok/s) | Decode (tok/s) | Accuracy |
|---|---|---:|---:|---|
| **Long Quote** (`quote`) | 4.7K → 4K | 0.66 s (cold) | **442.6** | — |
| **256K NIAH** (261,856 tok) | 3 needles (15/50/85%) | **3,876** | **198.1** | **3/3 pass** |
| **256K** (263K tok) | Go Code / EN Prose | **3,589 / 3,942** | **148.8 / 121.5** | — |
| **459K** (472K tok) | Go Code / EN Prose | **2,644 / 2,811** | **127.7 / 90.4** | — |

> Peak step-level throughput reaches **440–460 tok/s** when DSpark acceptance hits 5.5–6 tokens/step.

---

## What VoltInkling Patches on `sm_86`

Official `vllm/vllm-openai:inkling-2-mini` targets Hopper/Blackwell (`sm_90+`) and fails to boot on Ampere (`sm_86`). VoltInkling builds a lightweight layer in ~5 seconds with:

1. **Ampere `sm_86` Enablement:**
   - Lowers `Inkling2QuantConfig` minimum compute capability `90 -> 80`.
   - Strips Hopper-only PDL (`gdc_wait`, `gdc_launch_dependents`, `launch_pdl=True -> False`) in `nvidia/ops/*.py`.
   - Routes `conv_mix` to Triton `short_conv + attn_res` and vision encoder to FlashAttention 2.
   - Replaces `sm_80`-only C++ `reshape_and_cache_flash` in DSpark with CUDA-graph-safe `patches/triton_kv_write.py`.
2. **Native C++/CUDA `fast_moe_align.cu` (`-gencode arch=compute_86,code=sm_86`):**
   - Single-block fused CUDA kernel replacing 6 separate kernel launches per layer (288 -> 48 launches/step).
   - **3.24× faster** in CUDA Graph (**704 us -> 218 us** per 48-layer decode step).
3. **Fused TP-Aware INT8 DSpark Greedy Markov Head (`patches/fused_markov.py`):**
   - Quantizes the derived `fold_weight` `[V_local, 256]` per-row to INT8 on the fly at load time (**1.58× faster**, `391 -> 247 us` for 7 Markov steps, 100% lossless output since target verifies all drafts).
   - Computes `base_logits + fold_bias + latent @ fold_weight.T` and local `argmax` in a single HBM pass without materializing `[B, V_local]` logits.
   - Replaces **7× 402 KB NCCL `AllGather`** per decode step with **7× 16 B** `(max_val, global_idx)` exchange (**>25,000× less TP traffic**).
   - BF16 upstream version submitted as [vllm-project/vllm#70678](https://github.com/vllm-project/vllm/pull/70678).
4. **Software FP8 (E4M3FN) KV Cache on `sm_86` (524K tokens on 2×3090):**
   - Ports packed Ampere PTX E4M3FN -> FP16 decoding (`_load_fp8_kv_sm80`) and bit-exact software FP32 -> E4M3FN encoding (`_fp32_to_e4m3_sw`) to `sm_86`, keeping DSpark draft KV in BF16.
   - Doubles KV capacity from **260,917** to **524,122 tokens** (`KV_DTYPE=fp8 MAX_LEN=491520`).
5. **Low-M Triton BF16 GEMV on `sm_86`:**
   - Enables `sm12x_bf16_gemv` for `M <= 16, K >= 2048, N <= 16384` (up to **1.43× faster** than cuBLAS on `8×2304×2304` projections).
6. **FlashInfer PCIe IPC All-Reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`):**
   - Runs TP=2 all-reduce over PCIe 4.0 x8 PHB at **~8.7 us/call** (~0.85 ms/step across 96 calls), making 2×3090 scale cleanly without NVLink.
7. **Lossless SM86 Attention, Prefill & KV Optimizations (credits: [lulakien](https://github.com/lulakien/inkling2-mini-3090-recipe), [TheInfamousJrod](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)):**
   - `VLLM_SCONV_TAIL=1`: backs only readable short-conv history tail in KV cache (nearly doubles lossless BF16 KV capacity).
   - `INKLING2_FAR_ATTN=1` + `VLLM_ATTN_SM86_TUNE=1`: skips relative bias/masks on far key blocks and uses SM86-tuned `BN=32, warps=4, stages=3, SCALAR_PAGE` tiles.
   - `VLLM_ATTN_SPLITK=5` + `VLLM_ATTN_RES_2PASS=1`: split-KV full-attention prefill and bit-identical 2-pass `attn_res` (**+18–23% faster prefill** at 16K–200K).
   - `VLLM_DECODE_SPLIT_MULT=2`: higher SM86 decode split-KV occupancy (+10–19% deep-context decode).
   - `configs/humming_v3_tp2_sm86_unlocked.json` + `patches/skinny_gemm.py`: empirical SM86 Humming v3 NVFP4 MoE configs and split-K BF16 skinny GEMM for dynamic short-conv projections.

---

## Quick Start

### 1. Download original Inkling-2-Mini weights

```bash
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
```

### 2. Build & run with Docker Compose

```bash
git clone https://github.com/mdwitr0/VoltInkling.git && cd VoltInkling
cp .env.example .env   # edit MODEL_DIR if weights are stored elsewhere
docker compose up -d --build
docker compose logs -f voltinkling
```

Or use the launcher script directly:

```bash
docker build -f Dockerfile.sm86 -t voltinkling-sm86:latest .
MODEL_DIR=/path/to/Inkling-2-Mini ./serve.sh
```

The OpenAI-compatible API listens on `http://127.0.0.1:5840/v1` with model name `inkling-2-mini`.

### 3. Optional GPU clock lock & hardware tuning (recommended)

By default on Linux, RTX 3090 cards drop to **P8 (`210 MHz`)** between DSpark verify bursts and cap out at **P2 (`1800 MHz`, ~260 W)** under CUDA load, costing ~10% decode throughput (`372 -> 419 tok/s` on `quote`).

Our tested 2× RTX 3090 findings (PCIe 4.0 x8 PHB, no NVLink, Resizable BAR enabled):
- **350 W / `1920–2150 MHz`**: pushes `code` up to `323 tok/s` and `quote` to `422 tok/s`, but the upper RTX 3090 (`75°C / 317 W`) hits `Xid 13 / Xid 31` under sustained multi-request load due to backside GDDR6X thermals.
- **300 W / `1500–1800 MHz` (recommended 24/7 sweet spot)**: prevents P8 (`210 MHz`) drops between DSpark bursts without pushing the upper card past its sustained prefill stability ceiling — zero `Xid` errors across >700K tokens of back-to-back 16K/128K/200K cold prefill and decode.
- **CPU pinning**: on multi-CCD CPUs (e.g. Ryzen 9 7900X), setting `CPUSET=0-5` in `.env` keeps vLLM workers on a single L3 CCD and avoids cross-CCD scheduling jitter.

Apply immediately:

```bash
sudo ./gpu-tune.sh apply
# To revert:
sudo ./gpu-tune.sh reset
```

To persist the 300 W cap and `1650–1890 MHz` lock across reboots, add a systemd oneshot unit (`/etc/systemd/system/nvidia-power-limit.service`):

```ini
[Unit]
Description=NVIDIA power limit 300 W + clock lock 1650-1890 MHz on both RTX 3090
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -i 0 -pl 300
ExecStart=/usr/bin/nvidia-smi -i 1 -pl 300
ExecStart=/usr/bin/nvidia-smi -i 0,1 -lgc 1500,1800
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now nvidia-power-limit.service
```

---

## Profiles & Common Overrides

- **200k context, fastest code decode (default, BF16 KV — 260K tokens):**
  ```bash
  KV_DTYPE=bfloat16 MAX_LEN=204800 MAX_SEQS=1 GPU_UTIL=0.98 ./serve.sh
  ```
- **500k context mode (software FP8 E4M3 KV — 524K tokens on 2×3090, 443 tok/s quote):**
  ```bash
  KV_DTYPE=fp8 MAX_LEN=491520 MAX_SEQS=1 GPU_UTIL=0.98 ./serve.sh
  ```
- **124k context, 2 concurrent streams:**
  ```bash
  MAX_LEN=124000 MAX_SEQS=2 GPU_UTIL=0.96 ./serve.sh
  ```
- **Stop container:**
  ```bash
  ./serve.sh stop
  ```

---

## Reproducible Benchmarks

Both scripts use Python standard library only (zero extra dependencies):

```bash
# Code + Quote decode speed
python3 bench/quick_bench.py --url http://127.0.0.1:5840

# Cold 200K Needle-In-A-Haystack (3 needles at 15%, 50%, 85% depth)
python3 bench/niah_200k.py --url http://127.0.0.1:5840 --target-tokens 200000 --max-tokens 1024
```

---

## Requirements

- 2× NVIDIA RTX 3090 / 3090 Ti (`sm_86`, 24 GB VRAM each)
- NVIDIA driver supporting CUDA 13 (`580+`) + NVIDIA Container Toolkit
- Docker / Docker Compose
- ~20 GB disk space for `thinkingmachines/Inkling-2-Mini` weights

## License & Credits

Apache-2.0. Built on `vllm/vllm-openai:inkling-2-mini` with community Ampere optimizations credited to:
- [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning) (`humming_v3_tp2_sm86_unlocked.json` deterministic SM86 Humming MoE tuning)
- [`lulakien/inkling2-mini-3090-recipe`](https://github.com/lulakien/inkling2-mini-3090-recipe) & [`Pento95/HyperInkling`](https://github.com/Pento95/HyperInkling) (`skinny_gemm.py` and `VLLM_SCONV_TAIL` conv-state tail KV manager)
- vLLM upstream PRs [#69444](https://github.com/vllm-project/vllm/pull/69444), [#70581](https://github.com/vllm-project/vllm/pull/70581), and our [#70678](https://github.com/vllm-project/vllm/pull/70678).
