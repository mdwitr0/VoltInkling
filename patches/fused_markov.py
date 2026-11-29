# SPDX-License-Identifier: Apache-2.0
"""Fused DSpark greedy Markov head + local argmax for sm_86 (and TP>1).

Supports both BF16 and per-row INT8 quantized `fold_weight`:
- INT8 halves HBM reads for the 7x Markov steps (391 us -> 247 us, 1.58x faster)
  while keeping output 100% lossless (DSpark drafts are always verified by target).
- Eliminates 7x 402 KB NCCL AllGather per decode step, exchanging only 16 B/req.
"""

import torch
from vllm.triton_utils import tl, triton


def quantize_fold_weight_int8(fold_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization of folded Markov head [V_local, R]."""
    amax = fold_weight.abs().amax(dim=-1).clamp_min(1e-8)
    scale = (amax / 127.0).to(torch.float32).contiguous()
    w_i8 = torch.round(fold_weight.float() / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    return w_i8, scale


@triton.jit
def _fused_markov_block_max_int8_kernel(
    BaseLogits,     # [B, V_local] bf16
    FoldBias,       # [V_local] bf16
    FoldWeightI8,   # [V_local, R] int8
    FoldScale,      # [V_local] fp32
    Latent,         # [B, R] bf16
    OutVals,        # [B, NUM_BLOCKS] fp32
    OutIdxs,        # [B, NUM_BLOCKS] int32
    V_local,
    vocab_size,
    shard_offset,
    stride_base_b,
    stride_w_v,
    stride_lat_b,
    NUM_BLOCKS: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)

    cols = pid_n * BN + tl.arange(0, BN)
    global_cols = cols + shard_offset
    valid = (cols < V_local) & (global_cols < vocab_size)

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in tl.static_range(0, R, 64):
        ks = k0 + tl.arange(0, 64)
        w_i8 = tl.load(
            FoldWeightI8 + cols[:, None].to(tl.int64) * stride_w_v + ks[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.float32)
        lat = tl.load(Latent + b * stride_lat_b + ks).to(tl.float32)
        acc += tl.sum(w_i8 * lat[None, :], axis=1)

    scale = tl.load(FoldScale + cols, mask=valid, other=0.0).to(tl.float32)
    bias = tl.load(FoldBias + cols, mask=valid, other=0.0).to(tl.float32)
    base = tl.load(BaseLogits + b * stride_base_b + cols, mask=valid, other=0.0).to(tl.float32)

    bias_bf16 = (acc * scale + bias).to(tl.bfloat16).to(tl.float32)
    val = base + bias_bf16
    val = tl.where(valid & (val == val), val, float("-inf"))

    max_val, rel_idx = tl.max(val, axis=0, return_indices=True)
    max_global_idx = (pid_n * BN + rel_idx + shard_offset).to(tl.int32)

    tl.store(OutVals + b * NUM_BLOCKS + pid_n, max_val)
    tl.store(OutIdxs + b * NUM_BLOCKS + pid_n, max_global_idx)


@triton.jit
def _fused_markov_block_max_kernel(
    BaseLogits,     # [B, V_local] bf16
    FoldBias,       # [V_local] bf16
    FoldWeight,     # [V_local, R] bf16
    Latent,         # [B, R] bf16
    OutVals,        # [B, NUM_BLOCKS] fp32
    OutIdxs,        # [B, NUM_BLOCKS] int32
    V_local,
    vocab_size,
    shard_offset,
    stride_base_b,
    stride_w_v,
    stride_lat_b,
    NUM_BLOCKS: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)

    cols = pid_n * BN + tl.arange(0, BN)
    global_cols = cols + shard_offset
    valid = (cols < V_local) & (global_cols < vocab_size)

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in tl.static_range(0, R, 64):
        ks = k0 + tl.arange(0, 64)
        w = tl.load(
            FoldWeight + cols[:, None].to(tl.int64) * stride_w_v + ks[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        lat = tl.load(Latent + b * stride_lat_b + ks).to(tl.float32)
        acc += tl.sum(w * lat[None, :], axis=1)

    bias = tl.load(FoldBias + cols, mask=valid, other=0.0).to(tl.float32)
    base = tl.load(BaseLogits + b * stride_base_b + cols, mask=valid, other=0.0).to(tl.float32)

    bias_bf16 = (acc + bias).to(tl.bfloat16).to(tl.float32)
    val = base + bias_bf16
    val = tl.where(valid & (val == val), val, float("-inf"))

    max_val, rel_idx = tl.max(val, axis=0, return_indices=True)
    max_global_idx = (pid_n * BN + rel_idx + shard_offset).to(tl.int32)

    tl.store(OutVals + b * NUM_BLOCKS + pid_n, max_val)
    tl.store(OutIdxs + b * NUM_BLOCKS + pid_n, max_global_idx)


@triton.jit
def _reduce_blocks_kernel(
    BlockVals,      # [B, NUM_BLOCKS] fp32
    BlockIdxs,      # [B, NUM_BLOCKS] int32
    OutPacked,      # [B, 2] int32  (col 0 = float32 bits of max_val, col 1 = global_idx)
    NUM_BLOCKS: tl.constexpr,
    NB_POW2: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, NB_POW2)
    mask = offs < NUM_BLOCKS
    vals = tl.load(BlockVals + b * NUM_BLOCKS + offs, mask=mask, other=float("-inf"))

    max_val, best_pos = tl.max(vals, axis=0, return_indices=True)
    best_idx = tl.load(BlockIdxs + b * NUM_BLOCKS + best_pos)

    val_bits = max_val.to(tl.int32, bitcast=True)
    tl.store(OutPacked + b * 2 + 0, val_bits)
    tl.store(OutPacked + b * 2 + 1, best_idx)


def fused_markov_local_argmax_int8(
    base_logits: torch.Tensor,
    fold_bias: torch.Tensor,
    fold_weight_i8: torch.Tensor,
    fold_scale: torch.Tensor,
    latent: torch.Tensor,
    vocab_size: int,
    shard_offset: int,
) -> torch.Tensor:
    """INT8-weight fused Markov step + local argmax -> packed [B, 2] int32."""
    B, V_local = base_logits.shape
    R = fold_weight_i8.shape[1]
    BN = 128
    num_blocks = triton.cdiv(V_local, BN)

    block_vals = torch.empty((B, num_blocks), dtype=torch.float32, device=base_logits.device)
    block_idxs = torch.empty((B, num_blocks), dtype=torch.int32, device=base_logits.device)
    packed = torch.empty((B, 2), dtype=torch.int32, device=base_logits.device)

    _fused_markov_block_max_int8_kernel[(num_blocks, B)](
        base_logits,
        fold_bias,
        fold_weight_i8,
        fold_scale,
        latent,
        block_vals,
        block_idxs,
        V_local,
        vocab_size,
        shard_offset,
        base_logits.stride(0),
        fold_weight_i8.stride(0),
        latent.stride(0),
        NUM_BLOCKS=num_blocks,
        R=R,
        BN=BN,
        num_warps=4,
    )
    _reduce_blocks_kernel[(B,)](
        block_vals,
        block_idxs,
        packed,
        NUM_BLOCKS=num_blocks,
        NB_POW2=triton.next_power_of_2(num_blocks),
        num_warps=4,
    )
    return packed


def fused_markov_local_argmax(
    base_logits: torch.Tensor,
    fold_bias: torch.Tensor,
    fold_weight: torch.Tensor,
    latent: torch.Tensor,
    vocab_size: int,
    shard_offset: int,
) -> torch.Tensor:
    """BF16-weight fused Markov step + local argmax -> packed [B, 2] int32."""
    B, V_local = base_logits.shape
    R = fold_weight.shape[1]
    BN = 128
    num_blocks = triton.cdiv(V_local, BN)

    block_vals = torch.empty((B, num_blocks), dtype=torch.float32, device=base_logits.device)
    block_idxs = torch.empty((B, num_blocks), dtype=torch.int32, device=base_logits.device)
    packed = torch.empty((B, 2), dtype=torch.int32, device=base_logits.device)

    _fused_markov_block_max_kernel[(num_blocks, B)](
        base_logits,
        fold_bias,
        fold_weight,
        latent,
        block_vals,
        block_idxs,
        V_local,
        vocab_size,
        shard_offset,
        base_logits.stride(0),
        fold_weight.stride(0),
        latent.stride(0),
        NUM_BLOCKS=num_blocks,
        R=R,
        BN=BN,
        num_warps=4,
    )
    _reduce_blocks_kernel[(B,)](
        block_vals,
        block_idxs,
        packed,
        NUM_BLOCKS=num_blocks,
        NB_POW2=triton.next_power_of_2(num_blocks),
        num_warps=4,
    )
    return packed


def merge_tp_argmax(gathered_packed: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Merge [tp_size * B, 2] int32 gathered (val_bits, idx) -> [B] best global idx."""
    B = gathered_packed.shape[0] // tp_size
    p = gathered_packed.view(tp_size, B, 2)
    vals = p[:, :, 0].view(torch.float32)
    idxs = p[:, :, 1]
    best_rank = vals.argmax(dim=0)
    return idxs[best_rank, torch.arange(B, device=idxs.device)]
