#!/usr/bin/env python3
"""Apply Ampere (sm_86) enablement, software FP8 KV cache, and performance patches to vllm/models/inkling2."""
import glob
import os
import re

VLLM_ROOT = "/usr/local/lib/python3.14/dist-packages/vllm"
BASE = os.path.join(VLLM_ROOT, "models", "inkling2")


def replace_once(path: str, target: str, replacement: str, required: bool = True) -> None:
    text = open(path).read()
    if target not in text:
        if required:
            raise AssertionError(f"Expected target not found in {path}: {target[:90]!r}")
        return
    open(path, "w").write(text.replace(target, replacement, 1))


def patch_software_fp8_kv() -> None:
    """Enable software FP8 (E4M3FN) KV cache on Ampere SM80/SM86 (adapted from vLLM PR #70581)."""
    # A. Allow fp8 / fp8_e4m3 in Inkling2Attention on SM80/SM86
    attn_path = os.path.join(BASE, "nvidia", "attention.py")
    replace_once(
        attn_path,
        '        if current_platform.is_device_capability_family(120):\n'
        '            supported += ("float16", "fp8", "fp8_e4m3")',
        '        if current_platform.is_device_capability_family(120):\n'
        '            supported += ("float16", "fp8", "fp8_e4m3")\n'
        '        elif current_platform.is_device_capability(80) or current_platform.is_device_capability(86):\n'
        '            supported += ("fp8", "fp8_e4m3")',
    )

    # B. Keep DSpark draft KV cache in BF16 on SM80/SM86 (same as SM12x)
    spec_cfg = os.path.join(BASE, "speculator_config.py")
    replace_once(
        spec_cfg,
        """    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        super().adapt_draft_model_config(spec)
        if current_platform.is_device_capability_family(120):
            # The target's clipped, unit-scale FP8 cache does not describe the
            # draft's unnormalized values. Keep the draft cache in BF16.
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "auto"
            elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                raise ValueError("Inkling2 DSpark on SM12 requires BF16 draft KV")""",
        """    @classmethod
    def _enforce_bf16_draft_kv(cls, spec: "SpeculativeConfig") -> None:
        if (
            current_platform.is_device_capability_family(120)
            or current_platform.is_device_capability(80)
            or current_platform.is_device_capability(86)
        ):
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "auto"
            elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                raise ValueError("Inkling2 DSpark on SM80/SM86/SM12 requires BF16 draft KV")

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        super().adapt_draft_model_config(spec)
        cls._enforce_bf16_draft_kv(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        cls._enforce_bf16_draft_kv(spec)""",
    )

    # C. Packed SM80/SM86 PTX E4M3FN -> FP16(2^-8) loader in attention_sm90.py
    a90 = os.path.join(BASE, "nvidia", "ops", "attention_sm90.py")
    replace_once(
        a90,
        "from vllm.triton_utils import tl, triton",
        "from vllm.platforms import current_platform\nfrom vllm.triton_utils import tl, triton",
    )
    replace_once(
        a90,
        "    return tl.interleave(lo, hi).to(dtype)\n\n\n@triton.jit",
        '''    return tl.interleave(lo, hi).to(dtype)


@triton.jit
def _load_fp8_kv_sm80(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    )
    lo, hi = tl.inline_asm_elementwise(
        """{
            .reg .b32 t, s, m, n, f16x2;
            cvt.u32.u16 t, $2;
            prmt.b32 t, t, 0, 0x1404;
            and.b32 s, t, 0x80008000;
            and.b32 m, t, 0x7F007F00;
            shr.u32 m, m, 1;
            add.u32 n, m, 0x00800080;
            and.b32 n, n, 0x40004000;
            or.b32 f16x2, s, m;
            or.b32 f16x2, f16x2, n;
            mov.b32 {$0, $1}, f16x2;
        }""",
        "=h,=h,h",
        [pair],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    return tl.interleave(lo, hi).to(dtype)


@triton.jit''',
    )
    replace_once(
        a90,
        "    BLOCK_M: tl.constexpr,\n    BLOCK_N: tl.constexpr,\n):",
        "    BLOCK_M: tl.constexpr,\n    BLOCK_N: tl.constexpr,\n    SW_FP8: tl.constexpr = False,\n):",
    )
    replace_once(
        a90,
        "    qk_scale = softmax_scale * LOG2E",
        "    qk_scale = softmax_scale * (256.0 * LOG2E if SW_FP8 else LOG2E)",
    )
    replace_once(
        a90,
        "        if K.dtype.element_ty.primitive_bitwidth == 8:\n            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T",
        "        if SW_FP8:\n            k = _load_fp8_kv_sm80(K, kv_ptrs, key_valid, q.dtype, D).T\n        elif K.dtype.element_ty.primitive_bitwidth == 8:\n            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T",
    )
    replace_once(
        a90,
        "        if V.dtype.element_ty.primitive_bitwidth == 8:\n            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)",
        "        if SW_FP8:\n            v = _load_fp8_kv_sm80(V, kv_ptrs, key_valid, q.dtype, D)\n        elif V.dtype.element_ty.primitive_bitwidth == 8:\n            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)",
    )
    replace_once(
        a90,
        "    o = acc / tl.where(empty, 1.0, l_i)[:, None]\n    lse2 =",
        "    o = acc / tl.where(empty, 1.0, l_i)[:, None]\n    if SW_FP8:\n        o = o * 256.0\n    lse2 =",
    )
    replace_once(
        a90,
        "    num_tokens, num_heads, head_dim = q.shape\n    page, num_kv_heads = key_cache.shape[1:3]",
        """    sw_fp8 = key_cache.dtype == torch.float8_e4m3fn and (
        current_platform.is_device_capability(80, device_id=key_cache.device.index or 0)
        or current_platform.is_device_capability(86, device_id=key_cache.device.index or 0)
    )
    if sw_fp8:
        key_cache = key_cache.view(torch.uint8)
        value_cache = value_cache.view(torch.uint8)
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]""",
    )
    replace_once(
        a90,
        "    block_m = _block_m(max_query_len, group)\n    tokens_per_tile = block_m // group",
        """    block_m = _block_m(max_query_len, group)
    if sw_fp8 and block_m > 64 and group <= 64:
        block_m = 64
    tokens_per_tile = block_m // group""",
    )
    replace_once(
        a90,
        "        BLOCK_M=block_m,\n        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,\n        num_warps=8 if block_m >= 128 else 4,\n        num_stages=2,",
        "        BLOCK_M=block_m,\n        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,\n        SW_FP8=sw_fp8,\n        num_warps=8 if block_m >= 128 else 4,\n        num_stages=1 if (sw_fp8 and block_m >= 64) else 2,",
    )

    # D. Software FP32 -> E4M3FN encoder in sconv.py
    sc = os.path.join(BASE, "nvidia", "ops", "sconv.py")
    if "from vllm.platforms import current_platform" not in open(sc).read():
        replace_once(
            sc,
            "from vllm.triton_utils import tl, triton",
            "from vllm.platforms import current_platform\nfrom vllm.triton_utils import tl, triton",
        )
    replace_once(
        sc,
        "    FUSE_QR: tl.constexpr,\n):",
        "    FUSE_QR: tl.constexpr,\n    STORE_FP8_SW: tl.constexpr = False,\n):",
    )
    replace_once(
        sc,
        "            D,\n            DYNAMIC,\n            BT,\n        )",
        "            D,\n            DYNAMIC,\n            BT,\n            STORE_FP8_SW,\n        )",
    )
    replace_once(
        sc,
        "@triton.jit\ndef _kv_conv_tile(",
        """@triton.jit
def _fp32_to_e4m3_sw(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    clamped = tl.minimum(abs_bits, 0x43E00000)
    is_sub = clamped < 0x3C800000
    norm_rnd = clamped - (120 << 23) + 0x7FFFF + ((clamped >> 20) & 1)
    norm_byte = (norm_rnd >> 20) & 0x7F
    exp = clamped >> 23
    sig24 = (clamped & 0x7FFFFF) | 0x800000
    shift = tl.minimum(141 - exp, 25)
    half = 1 << (shift - 1)
    rem = sig24 & ((1 << shift) - 1)
    q = sig24 >> shift
    round_up = (rem > half) | ((rem == half) & ((q & 1) != 0))
    sub_byte = tl.where(exp < 116, 0, q + round_up.to(tl.uint32))
    mag = tl.where(is_nan, 0x7F, tl.where(is_sub, sub_byte, norm_byte))
    return (sign | mag).to(tl.uint8)


@triton.jit
def _kv_conv_tile(""",
    )
    replace_once(
        sc,
        "    D: tl.constexpr,\n    DYNAMIC: tl.constexpr,\n    BT: tl.constexpr,\n):",
        "    D: tl.constexpr,\n    DYNAMIC: tl.constexpr,\n    BT: tl.constexpr,\n    STORE_FP8_SW: tl.constexpr = False,\n):",
    )
    replace_once(
        sc,
        "    tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])",
        "    if STORE_FP8_SW:\n        tl.store(dst, _fp32_to_e4m3_sw(y), mask=(kv_slot >= 0)[:, None])\n    else:\n        tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])",
    )
    replace_once(
        sc,
        "    num_tokens = kv_slot_mapping.shape[0]\n    num_heads, head_dim = key_cache.shape[2:]",
        """    store_fp8_sw = key_cache.dtype == torch.float8_e4m3fn and (
        current_platform.is_device_capability(80, device_id=key_cache.device.index or 0)
        or current_platform.is_device_capability(86, device_id=key_cache.device.index or 0)
    )
    if store_fp8_sw:
        key_cache = key_cache.view(torch.uint8)
        value_cache = value_cache.view(torch.uint8)
    num_tokens = kv_slot_mapping.shape[0]
    num_heads, head_dim = key_cache.shape[2:]""",
    )
    replace_once(
        sc,
        "        FUSE_QR=not qr_tokens,\n        num_warps=4,",
        "        FUSE_QR=not qr_tokens,\n        STORE_FP8_SW=store_fp8_sw,\n        num_warps=4,",
    )


def patch_sm86_attention() -> None:
    """Apply lossless SM86 attention optimizations (FAR_ATTN, SM86_TUNE, SPLITK, ATTN_RES_2PASS, DECODE_SPLIT_MULT)."""
    # A. INKLING2_FAR_ATTN=1 & VLLM_ATTN_SM86_TUNE=1 in attention_sm90.py (compatible with SW_FP8)
    a90 = os.path.join(BASE, "nvidia", "ops", "attention_sm90.py")
    replace_once(
        a90,
        "import torch\n",
        "import os\n\nimport torch\n",
    )
    replace_once(
        a90,
        "from vllm.triton_utils import tl, triton\n",
        'from vllm.triton_utils import tl, triton\n\n_FAR = os.environ.get("INKLING2_FAR_ATTN", "0") == "1"\n_SM86_ATTN_TUNE = os.environ.get("VLLM_ATTN_SM86_TUNE", "0") == "1"\n',
    )
    replace_once(
        a90,
        "    SW_FP8: tl.constexpr = False,\n):",
        "    SW_FP8: tl.constexpr = False,\n    FAR: tl.constexpr = False,\n    SCALAR_PAGE: tl.constexpr = False,\n):",
    )
    replace_once(
        a90,
        "    kv_off = kv_head * stride_kv_h\n    for i in range(num_iters):",
        """    kv_off = kv_head * stride_kv_h
    num_far = 0
    if FAR and not DRAFT and WINDOW == 0:
        n_far = tl.maximum(pos_lo - E + 1, 0) // BLOCK_N
        num_far = tl.minimum(
            tl.maximum(n_far - n_lo - split + num_splits - 1, 0) // num_splits,
            num_iters,
        )
        for i in range(num_far):
            n = n_lo + split + i * num_splits
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            if SCALAR_PAGE:
                key0 = n * BLOCK_N
                page = tl.load(block_table + key0 // PAGE).to(tl.int64)
                kv_ptrs = (
                    page * stride_kv_blk
                    + ((key0 % PAGE) + tl.arange(0, BLOCK_N)) * stride_kv_slot
                    + kv_off
                )
            else:
                page = tl.load(block_table + keys // PAGE)
                kv_ptrs = (
                    page.to(tl.int64) * stride_kv_blk
                    + (keys % PAGE) * stride_kv_slot
                    + kv_off
                )
            if SW_FP8:
                k = _load_fp8_kv_sm80(K, kv_ptrs, keys < seqlen_k, q.dtype, D).T
            elif K.dtype.element_ty.primitive_bitwidth == 8:
                k = _load_fp8_kv(K, kv_ptrs, keys < seqlen_k, q.dtype, D).T
            else:
                k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None])
            s = tl.dot(q, k) * qk_scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            if SW_FP8:
                v = _load_fp8_kv_sm80(V, kv_ptrs, keys < seqlen_k, q.dtype, D)
            elif V.dtype.element_ty.primitive_bitwidth == 8:
                v = _load_fp8_kv(V, kv_ptrs, keys < seqlen_k, q.dtype, D)
            else:
                v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
    for i in range(num_far, num_iters):""",
    )
    replace_once(
        a90,
        "    _rel_attention_kernel[grid](",
        """    use_sm86_fast = (
        _SM86_ATTN_TUNE
        and not sw_fp8
        and window == 0
        and not draft
        and block_m >= 128
        and max_query_len >= 512
        and page >= 32
        and page % 32 == 0
        and key_cache.element_size() >= 2
    )
    _bn = 32 if use_sm86_fast else (64 if block_m >= 128 else 128 if block_m <= 32 else 64)
    _nw = 4 if use_sm86_fast else (8 if block_m >= 128 else 4)
    _ns = 3 if use_sm86_fast else (1 if (sw_fp8 and block_m >= 64) else 2)
    _rel_attention_kernel[grid](""",
    )
    replace_once(
        a90,
        """        BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        SW_FP8=sw_fp8,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=1 if (sw_fp8 and block_m >= 64) else 2,""",
        """        BLOCK_M=block_m,
        BLOCK_N=_bn,
        SW_FP8=sw_fp8,
        FAR=_FAR,
        SCALAR_PAGE=use_sm86_fast,
        num_warps=_nw,
        num_stages=_ns,""",
    )

    # B. VLLM_ATTN_SPLITK: split-KV full-attention prefill in nvidia/attention.py
    attn_path = os.path.join(BASE, "nvidia", "attention.py")
    replace_once(
        attn_path,
        "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention",
        """import os as _os_sk
from vllm.triton_utils import triton as _triton_sk
from .ops.attention import _rel_decode_combine_kernel
from .ops.attention_sm90 import MODE_OUT_LSE, MODE_PARTIAL, rel_attention

_SPLITK = max(0, min(int(_os_sk.environ.get("VLLM_ATTN_SPLITK", "0") or "0"), 8))


def _plan_splitk_prefill(is_local: bool, nt: int, seq_lens) -> int:
    if _SPLITK <= 1 or is_local or nt < 1024 or use_sm100_kernels():
        return 0
    if seq_lens is None or seq_lens.size == 0 or int(seq_lens.max()) < 32768:
        return 0
    try:
        if torch.cuda.is_current_stream_capturing():
            return 0
    except Exception:
        return 0
    blocks = int(seq_lens.min()) // 64
    return min(_SPLITK, blocks) if blocks >= 2 else 0""",
    )
    replace_once(
        attn_path,
        """        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None:
                num_splits, use_scheduler = plan_attention(
                    self.is_local,
                    md.query_lens_cpu[num_decodes:],
                    md.seq_lens_cpu[num_decodes:],
                    self.num_heads,
                    self.num_kv_heads,
                )
                self._fa4_attention(
                    md,
                    kv_cache,
                    clipped_q[num_decode_tokens:],
                    rel_logits[num_decode_tokens:],
                    out,
                    lse,
                    num_splits,
                    use_scheduler,
                    num_decodes,
                )
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )""",
        """        if num_decode_tokens < num_tokens:
            split_done = False
            if md is not None:
                num_dec_tok = md.num_decode_tokens if num_decodes else 0
                nt_pre = md.num_actual_tokens - num_dec_tok
                splitk = _plan_splitk_prefill(
                    self.is_local, nt_pre, md.seq_lens_cpu[num_decodes:]
                )
                if splitk > 1 and nt_pre > 0:
                    cu_q = md.query_start_loc[num_decodes:]
                    if num_decodes:
                        cu_q = cu_q - num_dec_tok
                    kc, vc = self._split_kv_cache(kv_cache)
                    try:
                        opart = q.new_empty(
                            (splitk, nt_pre, self.num_heads, self.head_dim),
                            dtype=torch.float32,
                        )
                        lpart = q.new_empty(
                            (splitk, nt_pre, self.num_heads), dtype=torch.float32
                        )
                    except torch.cuda.OutOfMemoryError:
                        opart = None
                        lpart = None
                    if opart is not None:
                        rel_attention(
                            clipped_q[num_decode_tokens : num_decode_tokens + nt_pre],
                            kc,
                            vc,
                            opart,
                            lpart,
                            rel_logits[num_decode_tokens:],
                            block_table=md.block_table[num_decodes:],
                            cache_seqlens=md.seq_lens[num_decodes:],
                            cu_seqlens_q=cu_q,
                            max_query_len=md.max_query_len,
                            softmax_scale=self.scaling,
                            window=0,
                            num_splits=splitk,
                            mode=MODE_PARTIAL,
                        )
                        _rel_decode_combine_kernel[(nt_pre, self.num_heads, 1)](
                            opart,
                            lpart,
                            gate[num_decode_tokens:],
                            sinks[num_decode_tokens:],
                            output[num_decode_tokens:],
                            nt_pre,
                            nt_pre,
                            gate.stride(0),
                            sinks.stride(0),
                            H=self.num_heads,
                            D=self.head_dim,
                            NUM_SPLITS=splitk,
                            BLOCK_S=_triton_sk.next_power_of_2(splitk),
                            BLOCK_D=self.head_dim,
                            GATED=True,
                            num_warps=1,
                            launch_pdl=False,
                        )
                        split_done = True
            if not split_done:
                out = q.new_empty(
                    (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                    dtype=torch.float32,
                )
                lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
                if md is not None:
                    num_splits, use_scheduler = plan_attention(
                        self.is_local,
                        md.query_lens_cpu[num_decodes:],
                        md.seq_lens_cpu[num_decodes:],
                        self.num_heads,
                        self.num_kv_heads,
                    )
                    self._fa4_attention(
                        md,
                        kv_cache,
                        clipped_q[num_decode_tokens:],
                        rel_logits[num_decode_tokens:],
                        out,
                        lse,
                        num_splits,
                        use_scheduler,
                        num_decodes,
                    )
                else:
                    out.zero_()
                    lse.zero_()
                gate_sink(
                    out,
                    gate[num_decode_tokens:],
                    lse.t(),
                    sinks[num_decode_tokens:],
                    output[num_decode_tokens:],
                )""",
    )

    # C. VLLM_DECODE_SPLIT_MULT in nvidia/ops/attention.py
    ops_attn = os.path.join(BASE, "nvidia", "ops", "attention.py")
    replace_once(
        ops_attn,
        "    return max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))",
        """    import os as _os_dm
    _dm = int(_os_dm.environ.get("VLLM_DECODE_SPLIT_MULT", "1") or "1")
    base_splits = max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))
    if _dm > 1:
        return min(128, base_splits * _dm)
    return base_splits""",
    )

    # D. VLLM_ATTN_RES_2PASS=1: bit-identical 2-pass prefill attn_res in nvidia/ops/attn_res.py
    ar_path = os.path.join(BASE, "nvidia", "ops", "attn_res.py")
    replace_once(
        ar_path,
        "@triton.jit\ndef _attn_res_row_kernel(",
        '''import os as _os_ar


@triton.jit
def _attn_res_2pass_kernel(
    Stack,
    Last,
    Addend,
    Queries,
    NormW,
    Out,
    stride_s,
    T,
    eps,
    norm_eps,
    D: tl.constexpr,
    N_STACK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    NORMALIZE: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Bit-identical 2-pass prefill attn_res for D=2304, BLOCK_D=1024."""
    t = tl.program_id(1).to(tl.int64)
    q_off = tl.program_id(0) * D
    row_off = t * D
    n_idx = tl.arange(0, BLOCK_N)
    d = tl.arange(0, BLOCK_D)
    o0 = d
    o1 = BLOCK_D + d
    o2 = 2 * BLOCK_D + d
    m0 = o0 < D
    m1 = o1 < D
    m2 = o2 < D

    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        sq = tl.zeros((BLOCK_D,), tl.float32)
        dots = tl.zeros((BLOCK_D,), tl.float32)
        x = _load_source(Stack, stride_s, Last, Addend, row_off, o0, m0, n, N_STACK, HAS_ADDEND)
        q = tl.load(Queries + q_off + o0, m0, other=0)
        sq = tl.fma(x, x, sq)
        dots = tl.fma(q, x, dots)
        x = _load_source(Stack, stride_s, Last, Addend, row_off, o1, m1, n, N_STACK, HAS_ADDEND)
        q = tl.load(Queries + q_off + o1, m1, other=0)
        sq = tl.fma(x, x, sq)
        dots = tl.fma(q, x, dots)
        x = _load_source(Stack, stride_s, Last, Addend, row_off, o2, m2, n, N_STACK, HAS_ADDEND)
        q = tl.load(Queries + q_off + o2, m2, other=0)
        sq = tl.fma(x, x, sq)
        dots = tl.fma(q, x, dots)
        rstd = rsqrt(tl.fma(tl.sum(sq), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        logits = tl.where(n_idx == n, tl.sum(dots) * rstd, logits)

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms

    a0 = _mix(Stack, stride_s, Last, Addend, row_off, o0, m0, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D) * inv_sum
    a1 = _mix(Stack, stride_s, Last, Addend, row_off, o1, m1, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D) * inv_sum
    a2 = _mix(Stack, stride_s, Last, Addend, row_off, o2, m2, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D) * inv_sum
    out = Out + tl.program_id(0).to(tl.int64) * T * D + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(a0 * a0)
        sum_sq += tl.sum(a1 * a1)
        sum_sq += tl.sum(a2 * a2)
        out_rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        w0 = tl.load(NormW + q_off + o0, m0, other=0).to(tl.float32)
        tl.store(out + o0, (a0 * out_rstd * w0).to(Out.dtype.element_ty), m0)
        w1 = tl.load(NormW + q_off + o1, m1, other=0).to(tl.float32)
        tl.store(out + o1, (a1 * out_rstd * w1).to(Out.dtype.element_ty), m1)
        w2 = tl.load(NormW + q_off + o2, m2, other=0).to(tl.float32)
        tl.store(out + o2, (a2 * out_rstd * w2).to(Out.dtype.element_ty), m2)
    else:
        tl.store(out + o0, a0.to(Out.dtype.element_ty), m0)
        tl.store(out + o1, a1.to(Out.dtype.element_ty), m1)
        tl.store(out + o2, a2.to(Out.dtype.element_ty), m2)


@triton.jit
def _attn_res_row_kernel(''',
    )
    replace_once(
        ar_path,
        """        _attn_res_row_kernel[grid](
            *args, **meta, BLOCK_A=block_a, BLOCK_B=block_b, num_warps=8
        )
    else:""",
        """        _attn_res_row_kernel[grid](
            *args, **meta, BLOCK_A=block_a, BLOCK_B=block_b, num_warps=8
        )
    elif d == 2304 and _os_ar.environ.get("VLLM_ATTN_RES_2PASS", "0") == "1":
        _attn_res_2pass_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)
    else:""",
    )


def main() -> None:
    # 1. Allow Ampere sm_80/sm_86 in Inkling2QuantConfig
    replace_once(os.path.join(BASE, "quant_config.py"), "return 90", "return 80")

    # 2. Route conv_mix on sm<90 to Triton short_conv + attn_res
    replace_once(
        os.path.join(BASE, "nvidia", "ops", "conv_mix.py"),
        "if current_platform.is_device_capability_family(120):",
        "if current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90):",
    )

    # 3. Use FA2 (version=2) for vision encoder on sm<90
    replace_once(
        os.path.join(BASE, "nvidia", "vision.py"),
        "version = 2 if current_platform.is_device_capability_family(120) else 3",
        "version = 2 if (current_platform.is_device_capability_family(120) or not current_platform.has_device_capability(90)) else 3",
        required=False,
    )

    # 4. Use native sm_86 CUDA fast_moe_align + optional empirical SM86 Humming tuning in moe_sm90.py
    m90_path = os.path.join(BASE, "nvidia", "ops", "moe_sm90.py")
    replace_once(
        m90_path,
        "from vllm.model_executor.layers.fused_moe.moe_align_block_size import (\n    moe_align_block_size,\n)",
        "from .triton_moe_align import triton_moe_align_block_size as moe_align_block_size",
    )
    replace_once(
        m90_path,
        """            # Stream-K adds the K slices into the output with bf16 atomics,
            # whose order (and so the result) changes from run to run.
            for _, _, kernel_config in tuning:
                kernel_config["use_stream_k"] = False""",
        """            import os as _os_hm
            _tune_path = _os_hm.environ.get("VLLM_HUMMING_SM86_TUNE", "")
            if _tune_path and _os_hm.path.exists(_tune_path):
                _custom = json.loads(open(_tune_path).read())
                _key = f"{'nvfp4' if nvfp4 else 'mxfp8'}_{name}_{n}_{k}"
                if _key in _custom:
                    tuning = _custom[_key]
            for _, _, kernel_config in tuning:
                kernel_config["use_stream_k"] = False""",
    )

    # 4b. Use skinny_gemm for (T<=16, 2304) x (16, 2304) dynamic sconv projection on sm<90 (~13us -> ~4us x 48 layers)
    replace_once(
        os.path.join(BASE, "nvidia", "sconv.py"),
        "        return nn.functional.linear(x, self.weight_proj)",
        """        if (
            2 <= x.shape[0] <= 16
            and x.dim() == 2
            and torch.cuda.get_device_capability(x.device)[0] < 9
        ):
            from .ops.skinny_gemm import eligible, skinny_gemm

            if eligible(x, self.weight_proj):
                return skinny_gemm(x, self.weight_proj)
        return nn.functional.linear(x, self.weight_proj)""",
    )

    # 4c. VLLM_SCONV_TAIL=1: back only readable conv history tail in KV cache (doubles BF16 KV: 260K -> ~530K)
    sconv_swa = os.path.join(VLLM_ROOT, "models", "inkling", "nvidia", "sconv_swa_attn.py")
    replace_once(
        sconv_swa,
        "from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager",
        """import os
from dataclasses import dataclass as _dataclass

from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)""",
    )
    replace_once(
        sconv_swa,
        "_K, _V, _ATTN, _MLP = 0, 1, 2, 3\n\n\n@dataclass",
        """_K, _V, _ATTN, _MLP = 0, 1, 2, 3

_SCONV_TAIL = os.environ.get("VLLM_SCONV_TAIL", "0") == "1"


class SconvStateManager(DFlashSlidingWindowManager):
    @_dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        hit_alignment_tokens: int = 0

        @property
        def tail_tokens(self) -> int:
            return (
                self.sliding_window
                + self.num_speculative_tokens * self.max_in_flight_steps
                + self.hit_alignment_tokens
            )

    find_longest_cache_hit = SlidingWindowManager.__dict__["find_longest_cache_hit"]
    reachable_block_mask = SlidingWindowManager.__dict__["reachable_block_mask"]

    def __init__(self, kv_cache_group, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SconvStateManager.Params)
        assert self.cache_hit_alignment_tokens <= params.hit_alignment_tokens


@dataclass""",
    )
    replace_once(
        sconv_swa,
        "        return SlidingWindowManager.layer_config(\n            spec, sliding_window=self.sliding_window\n        )",
        """        if _SCONV_TAIL:
            return SconvStateManager.layer_config(
                spec,
                sliding_window=self.sliding_window,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
                max_in_flight_steps=vllm_config.max_concurrent_batches,
                num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                hit_alignment_tokens=vllm_config.cache_config.block_size
                * (2 if str(vllm_config.cache_config.cache_dtype).startswith("fp8") else 1),
            )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window
        )""",
    )

    # 5. Disable sm_80-only fused C++ vocab_parallel_embedding
    vpe = os.path.join(VLLM_ROOT, "model_executor", "layers", "vocab_parallel_embedding.py")
    replace_once(vpe, "if self.use_fused_embedding:", "if False and self.use_fused_embedding:")
    replace_once(vpe, "if not self.use_fused_embedding:", "if True:")

    # 6. DSpark: Triton KV writer + INT8-quantized fused TP-aware greedy Markov argmax
    dsp = os.path.join(BASE, "nvidia", "dspark.py")
    replace_once(
        dsp,
        "        impl = cast(FlashAttentionImpl, self.attn.impl)\n        impl.do_kv_cache_update(self.attn, k, v, self.attn.kv_cache, slot_mapping)",
        "        from .ops.triton_kv_write import triton_write_kv\n        triton_write_kv(k, v, self.attn.kv_cache, slot_mapping)",
    )
    replace_once(
        dsp,
        """            self.fold_weight[rows].copy_(head @ projection)
            self.fold_bias[rows].copy_(head @ bias)""",
        """            self.fold_weight[rows].copy_(head @ projection)
            self.fold_bias[rows].copy_(head @ bias)
        from .ops.fused_markov import quantize_fold_weight_int8
        w_i8, w_scale = quantize_fold_weight_int8(self.fold_weight)
        if getattr(self, "fold_weight_i8", None) is None:
            self.fold_weight_i8 = w_i8
            self.fold_scale = w_scale
        else:
            self.fold_weight_i8.copy_(w_i8)
            self.fold_scale.copy_(w_scale)""",
    )
    m_target = """    def markov_argmax(
        self, base_logits: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        \"\"\"`markov_logits(...).argmax(-1)`, NaN as -inf.\"\"\"
        return greedy_argmax(self.markov_logits(base_logits, bias))"""
    m_repl = m_target + """

    def markov_step_argmax(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        context: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        \"\"\"INT8-weight fused greedy Markov step + local argmax + 16-byte TP merge.\"\"\"
        from .ops.fused_markov import fused_markov_local_argmax_int8, merge_tp_argmax

        head = self.model.markov_head
        assert getattr(head, "fold_weight_i8", None) is not None and head.fold_bias is not None
        inputs = torch.cat([state, head.markov_w1(prev_tokens)], dim=-1)
        weight = head.rnn_proj.weight[:, : 2 * head.markov_rank]
        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
        state, latent = markov_gate(raw, state)

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tp_group().rank_in_group if tp_size > 1 else 0
        shard_offset = tp_rank * base_logits.shape[1]
        packed = fused_markov_local_argmax_int8(
            base_logits,
            head.fold_bias,
            head.fold_weight_i8,
            head.fold_scale,
            latent,
            self.config.vocab_size,
            shard_offset,
        )
        gathered = tensor_model_parallel_all_gather(packed, dim=0) if tp_size > 1 else packed
        return state, merge_tp_argmax(gathered, tp_size).to(prev_tokens.dtype)"""
    replace_once(dsp, m_target, m_repl)

    # 7. Hook markov_step_argmax into speculator.py for greedy drafting
    replace_once(
        os.path.join(BASE, "speculator.py"),
        """        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
        """        for i in range(n_spec):
            if self.draft_logits is None and hasattr(self.model, "markov_step_argmax"):
                state, prev = self.model.markov_step_argmax(
                    state, prev, context[i], base_logits[:, i]
                )
            else:
                state, bias = self.model.markov_step(state, prev, context[i])
                if self.draft_logits is None:
                    prev = self.model.markov_argmax(base_logits[:, i], bias)
                else:
                    logits = self.model.markov_logits(base_logits[:, i], bias)
                    prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev""",
    )

    # 8. Enable low-M Triton BF16 GEMV on sm_86 for K>=2048, N<=16384
    replace_once(
        os.path.join(BASE, "nvidia", "ops", "gemv.py"),
        "        and current_platform.is_device_capability_family(120)",
        "        and (current_platform.is_device_capability_family(120) or (current_platform.is_device_capability(86) and weight.shape[1] >= 2048 and weight.shape[0] <= 16384))",
    )

    # 9. Enable software FP8 E4M3FN KV cache on SM80/SM86
    patch_software_fp8_kv()

    # 9b. Lossless SM86 attention optimizations (FAR_ATTN, SM86_TUNE, SPLITK, ATTN_RES_2PASS, DECODE_SPLIT_MULT)
    patch_sm86_attention()

    # 10. Strip Hopper-only PDL (gdc_wait / gdc_launch_dependents / launch_pdl=True)
    ops_dir = os.path.join(BASE, "nvidia", "ops")
    patched = 0
    for path in sorted(glob.glob(os.path.join(ops_dir, "*.py"))):
        orig = open(path).read()
        new = re.sub(r"tl\.extra\.cuda\.gdc_wait\(\)", "pass  # sm86: no PDL", orig)
        new = re.sub(r"tl\.extra\.cuda\.gdc_launch_dependents\(\)", "pass  # sm86: no PDL", new)
        new = new.replace("launch_pdl=True", "launch_pdl=False")
        if new != orig:
            open(path, "w").write(new)
            patched += 1

    print(f"VoltInkling sm_86 patches applied (INT8 DSpark + SW FP8 KV + PDL stripped in {patched} ops files).")


if __name__ == "__main__":
    main()
