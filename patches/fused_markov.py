# SPDX-License-Identifier: Apache-2.0
"""Fused DSpark greedy Markov head + local argmax for sm_86 (and TP>1).

Replaces:
  1) torch.addmm(fold_bias, latent, fold_weight.T)   -> writes [B, V_local]
  2) add_softcap(base_logits, bias, cap)             -> reads/writes [B, V_local]
  3) tensor_model_parallel_all_gather(logits)        -> 400KB NCCL AllGather x7/step
  4) greedy_argmax(logits)                           -> reads [B, V]
with a single HBM pass (fused matvec + base_logits + bias -> block argmax)
and a tiny 16-byte all-gather of (max_val, global_idx) per TP rank.

Mathematically exact for greedy argmax because softcap(x) = cap * tanh(x / cap)
is strictly monotonically increasing on (-inf, +inf).
"""

import torch
from vllm.triton_utils import tl, triton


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

    r_offs = tl.arange(0, R)
    # Load latent[b, :R] -> [R] fp32
    lat = tl.load(Latent + b * stride_lat_b + r_offs).to(tl.float32)

    # Compute dot(FoldWeight[cols, :R], lat) in fp32
    # Split R into chunks of 64 to keep register pressure low and maximize HBM throughput
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in tl.static_range(0, R, 64):
        ks = k0 + tl.arange(0, 64)
        w = tl.load(
            FoldWeight + cols[:, None].to(tl.int64) * stride_w_v + ks[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        l_chunk = tl.load(Latent + b * stride_lat_b + ks).to(tl.float32)
        acc += tl.sum(w * l_chunk[None, :], axis=1)

    bias = tl.load(FoldBias + cols, mask=valid, other=0.0).to(tl.float32)
    base = tl.load(BaseLogits + b * stride_base_b + cols, mask=valid, other=0.0).to(tl.float32)

    # Match reference rounding: bias_out = bf16(fold_bias + dot), total = fp32(base) + fp32(bias_out)
    bias_bf16 = (acc + bias).to(tl.bfloat16).to(tl.float32)
    val = base + bias_bf16

    # NaN -> -inf (same as greedy_argmax), invalid -> -inf
    is_valid = valid & (val == val)
    val = tl.where(is_valid, val, float("-inf"))

    # Find max value and smallest index achieving it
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
    idxs = tl.load(BlockIdxs + b * NUM_BLOCKS + offs, mask=mask, other=0)

    max_val, best_pos = tl.max(vals, axis=0, return_indices=True)
    best_idx = tl.load(BlockIdxs + b * NUM_BLOCKS + best_pos)

    # Store float32 bitpattern as int32 alongside global_idx
    val_bits = max_val.to(tl.int32, bitcast=True)
    tl.store(OutPacked + b * 2 + 0, val_bits)
    tl.store(OutPacked + b * 2 + 1, best_idx)


def fused_markov_local_argmax(
    base_logits: torch.Tensor,
    fold_bias: torch.Tensor,
    fold_weight: torch.Tensor,
    latent: torch.Tensor,
    vocab_size: int,
    shard_offset: int,
) -> torch.Tensor:
    """Return packed [B, 2] int32 tensor of (max_val_fp32_bits, global_idx) for this TP shard."""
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
    """Merge [tp_size * B, 2] int32 gathered (val_bits, idx) -> [B] int64/int32 best global idx."""
    # gathered_packed from all_gather(dim=0) has shape [tp_size * B, 2]
    B = gathered_packed.shape[0] // tp_size
    p = gathered_packed.view(tp_size, B, 2)
    vals = p[:, :, 0].view(torch.float32)  # [tp_size, B]
    idxs = p[:, :, 1]                      # [tp_size, B]
    best_rank = vals.argmax(dim=0)         # [B]
    return idxs[best_rank, torch.arange(B, device=idxs.device)]
