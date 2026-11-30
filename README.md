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

Runs the **original NVFP4 / MXFP8 weights** (no GPTQ/GGUF requantization loss) with **pure BF16 KV cache up to ~414K–493K tokens** (via `VLLM_SCONV_TAIL=1`) or **791K tokens with software FP8 E4M3 KV**, **DSpark `k=7` speculative decoding** with per-row **INT8 folded Markov head**, empirical **Humming v3 SM86 MoE tuning**, lossless **SM86 attention/prefill optimizations** (`FAR_ATTN`, `SM86_TUNE`, `SPLITK=5`, `ATTN_RES_2PASS`, `DECODE_SPLIT_MULT=2`), and custom `sm_86` CUDA/Triton kernels on top of `vllm/vllm-openai:inkling-2-mini`.

- **Upstream vLLM PR:** [vllm-project/vllm#70678](https://github.com/vllm-project/vllm/pull/70678) (*Fuse greedy DSpark Markov argmax and avoid full-vocab TP all-gather*)
- **vLLM fork branch:** [mdwitr0/vllm (`perf/inkling2-dspark-tp-argmax`)](https://github.com/mdwitr0/vllm/tree/perf/inkling2-dspark-tp-argmax)

## Which config to pick?

| Goal | `.env` overrides | KV Capacity | What you get |
|---|---|---:|---|
| **Default (lossless BF16, max speed)** | `KV_DTYPE=bfloat16`, `MAX_LEN=262144`, `MAX_BATCHED=4096` | **414K (BF16)** | **334.1 tok/s** code, **438.5 tok/s** quote, **8,333 tok/s** 16K prefill, **209.7 tok/s** 200K NIAH |
| **Max lossless BF16 context (~493K)** | `KV_DTYPE=bfloat16`, `MAX_LEN=458752`, `MAX_BATCHED=2048` | **493K (BF16)** | **335.4 tok/s** code, ~493K pure BF16 KV on 2×3090 |
| **Long context (791K FP8 KV)** | `KV_DTYPE=fp8`, `MAX_LEN=491520`, `MAX_SEQS=1` | **791K (FP8)** | **198.0 tok/s** at 128K code, **150.3 tok/s** at 128K prose, **164.5 tok/s** at 200K code |
| **2-stream agents (`c=2`)** | `KV_DTYPE=bfloat16`, `MAX_LEN=262144`, `MAX_SEQS=2` | **410K (BF16)** | **316.5 tok/s** short code (+44%), **341.7 tok/s** 16K code (+59%, ~145–175 tok/s per stream) |

---

## Benchmarks (2× RTX 3090, PCIe 4.0 x8, no NVLink, `c=1`)

All 4 configurations below were benchmarked back-to-back on the same dual RTX 3090 host (`300 W`, locked `1500–1800 MHz`, [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock)), `TP=2`, `DSpark k=7`, `temperature=0`, English prompts, with JIT warmup before timing and **prefix cache busted (`~0.6%` cache hit verified in vLLM logs)**:

### Apples-to-Apples Zero-Cache Comparison (16K / 128K / 200K Cold)

| Metric | **VoltInkling v4** *(BF16 lossless)* | **VoltInkling v4** *(FP8 KV)* | **lulakien** *(W8 + BF16)* | **TheInfamousJrod** *(BF16 lossless)* |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | 414K *(493K @ MB=2048)* | **791K** | 299K *(530K in 512k)* | 410K |
| **`code` (short decode)** | **334.1 tok/s** | 258.0 tok/s | 320.5 tok/s | 291.0 tok/s |
| **`quote` (4.7K → 4K)** | 438.5 tok/s | 389.4 tok/s | 418.2 tok/s | **456.5 tok/s** |
| **16K Code — prefill** | **8,284 tok/s** | 8,159 tok/s | 7,691 tok/s | 8,266 tok/s |
| **16K Code — decode** | **236.1 tok/s** | 208.1 tok/s | 223.9 tok/s | 203.1 tok/s |
| **16K Prose — prefill** | **8,333 tok/s** | 8,187 tok/s | 7,760 tok/s | 8,327 tok/s |
| **16K Prose — decode** | 144.4–161.5 tok/s | 148.6 tok/s | **163.6 tok/s** | 153.4 tok/s |
| **128K Code — prefill** | **6,278 tok/s** | 5,984 tok/s | 6,170 tok/s | 6,243 tok/s |
| **128K Code — decode** | 187.4 tok/s | **198.0 tok/s** | 184.2 tok/s | 178.9 tok/s |
| **128K Prose — prefill** | **6,477 tok/s** | 6,159 tok/s | 6,157 tok/s | 6,468 tok/s |
| **128K Prose — decode** | 145.9 tok/s | **150.3 tok/s** | 145.3 tok/s | 146.1 tok/s |
| **200K Code — prefill** | **5,665 tok/s** | 5,266 tok/s | 5,420 tok/s | 5,644 tok/s |
| **200K Code — decode** | 145.7 tok/s | 164.5 tok/s | 168.6 tok/s | **169.2 tok/s** |
| **200K Prose — prefill** | **5,479 tok/s** | 5,257 tok/s | 5,336 tok/s | 5,472 tok/s |
| **200K Prose — decode** | **135.4 tok/s** | 123.8 tok/s | 124.5 tok/s | 113.2 tok/s |

### Long-Context Retrieval & Concurrency (`VoltInkling v4`)

- **Cold 200K NIAH (BF16 lossless, `199,977` tok, 0% prefix cache):** **5,731.4 tok/s** prefill (`34.89 s`), **209.7 tok/s** decode, **3/3 needles found** (15%, 50%, 85%).
- **Cold 256K NIAH (FP8 KV, `261,856` tok, 0% prefix cache):** **3,876.0 tok/s** prefill, **198.1 tok/s** decode, **3/3 needles found**.
- **2-stream concurrency (`c=2`, BF16 lossless, unique cold prompts):** **316.5 tok/s** aggregate short code (`174.9 tok/s`/stream, **+44%**) and **341.7 tok/s** aggregate at 16K context (`144.7 tok/s`/stream, **+59%**).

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
4. **Software FP8 (E4M3FN) KV Cache on `sm_86` (up to 791K tokens on 2×3090):**
   - Ports packed Ampere PTX E4M3FN -> FP16 decoding (`_load_fp8_kv_sm80`) and bit-exact software FP32 -> E4M3FN encoding (`_fp32_to_e4m3_sw`) to `sm_86`, keeping DSpark draft KV in BF16.
   - Combined with `VLLM_SCONV_TAIL=1`, expands KV capacity from **260,917** to **790,996 tokens** (`KV_DTYPE=fp8 MAX_LEN=491520`) and reaches **198.0 tok/s** decode at 128K code.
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

To persist the 300 W cap and `1500–1800 MHz` lock across reboots, add a systemd oneshot unit (`/etc/systemd/system/nvidia-power-limit.service`):

```ini
[Unit]
Description=NVIDIA power limit 300 W + clock lock 1500-1800 MHz on both RTX 3090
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

- **262k context, fastest lossless BF16 (default — 414K KV tokens):**
  ```bash
  KV_DTYPE=bfloat16 MAX_LEN=262144 MAX_BATCHED=4096 MAX_SEQS=1 GPU_UTIL=0.98 ./serve.sh
  ```
- **458k context, lossless BF16 (493K KV tokens on 2×3090):**
  ```bash
  KV_DTYPE=bfloat16 MAX_LEN=458752 MAX_BATCHED=2048 MAX_SEQS=1 GPU_UTIL=0.98 ./serve.sh
  ```
- **500k–791k context mode (software FP8 E4M3 KV — 791K KV tokens, 198 tok/s at 128K code):**
  ```bash
  KV_DTYPE=fp8 MAX_LEN=491520 MAX_SEQS=1 GPU_UTIL=0.98 ./serve.sh
  ```
- **262k context, 2 concurrent streams (`c=2`, up to 342 tok/s aggregate):**
  ```bash
  MAX_LEN=262144 MAX_SEQS=2 GPU_UTIL=0.98 ./serve.sh
  ```
- **Stop container:**
  ```bash
  ./serve.sh stop
  ```

---

## Reproducible Benchmarks

All scripts use Python standard library only (zero extra dependencies):

```bash
# Code + Quote decode speed
python3 bench/quick_bench.py --url http://127.0.0.1:5840

# Cold 16K / 128K / 200K Code & English Prose depth grid (0% prefix cache)
python3 bench/depth_bench.py --url http://127.0.0.1:5840 --depths 16,128,200 --max-tokens 768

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
