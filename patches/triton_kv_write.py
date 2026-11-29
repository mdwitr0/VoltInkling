# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph-safe Triton KV-cache writer for sm_86 GPUs (replaces sm_80-only reshape_and_cache_flash)."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _write_kv_kernel(
    KPtr, VPtr, KCachePtr, VCachePtr, SlotsPtr,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_c_blk, stride_c_off, stride_c_h, stride_c_d,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(SlotsPtr + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, HEAD_DIM)
    k = tl.load(KPtr + t * stride_k_t + h * stride_k_h + d * stride_k_d)
    v = tl.load(VPtr + t * stride_v_t + h * stride_v_h + d * stride_v_d)
    dst = blk * stride_c_blk + off * stride_c_off + h * stride_c_h + d * stride_c_d
    tl.store(KCachePtr + dst, k)
    tl.store(VCachePtr + dst, v)


def triton_write_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write k, v [T, H, D] into kv_cache (LBNHC: [num_blocks, H, block_size, 2*D] or 5D [2, B, N, H, D])."""
    T = min(k.shape[0], slot_mapping.shape[0])
    H, D = k.shape[1], k.shape[2]
    if T == 0 or kv_cache.numel() == 0:
        return
    if kv_cache.ndim == 4:
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        k_cache, v_cache = kv_cache.transpose(1, 2).split(D, dim=-1)
        block_size = k_cache.shape[1]
        s_blk, s_off, s_h, s_d = k_cache.stride()
    else:
        k_cache = kv_cache[0]
        v_cache = kv_cache[1]
        if k_cache.shape[2] == H and k_cache.shape[3] == D:
            block_size = k_cache.shape[1]
            s_blk, s_off, s_h, s_d = k_cache.stride()
        else:
            block_size = k_cache.shape[2]
            s_blk, s_h, s_off, s_d = k_cache.stride()

    _write_kv_kernel[(T, H)](
        k, v, k_cache, v_cache, slot_mapping,
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        s_blk, s_off, s_h, s_d,
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
    )
