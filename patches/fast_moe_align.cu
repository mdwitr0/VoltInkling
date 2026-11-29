#include <cuda_runtime.h>
#include <cstdint>

// Single-block fused moe_align_block_size for sm_86 (Ampere).
// Replaces 6 separate kernel launches (3x fill + count + serial cumsum + scatter) with 1 CUDA kernel.
template <int MAX_EXPERTS>
__global__ void fast_moe_align_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int32_t numel,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks)
{
    __shared__ int32_t s_counts[MAX_EXPERTS];
    __shared__ int32_t s_offsets[MAX_EXPERTS];
    __shared__ int32_t s_blk_starts[MAX_EXPERTS];

    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    // 1. Initialize shared counts and output buffers in parallel
    for (int e = tid; e < num_experts; e += nthreads) {
        s_counts[e] = 0;
    }
    for (int i = tid; i < max_num_tokens_padded; i += nthreads) {
        sorted_ids[i] = numel;
    }
    for (int i = tid; i < max_num_m_blocks; i += nthreads) {
        expert_ids[i] = -1;
    }
    __syncthreads();

    // 2. Count tokens per expert in shared memory
    for (int i = tid; i < numel; i += nthreads) {
        int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    // 3. Exclusive prefix sum of padded counts
    if (tid == 0) {
        int32_t acc_tok = 0;
        for (int e = 0; e < num_experts; ++e) {
            int32_t c = s_counts[e];
            int32_t nb = (c + block_size - 1) / block_size;
            s_offsets[e] = acc_tok;
            s_blk_starts[e] = acc_tok / block_size;
            acc_tok += nb * block_size;
        }
        num_tokens_post_pad[0] = acc_tok;
    }
    __syncthreads();

    // 4. Fill expert_ids in parallel across experts
    for (int e = tid; e < num_experts; e += nthreads) {
        int32_t c = s_counts[e];
        if (c > 0) {
            int32_t s_blk = s_blk_starts[e];
            int32_t nb = (c + block_size - 1) / block_size;
            for (int b = 0; b < nb; ++b) {
                int32_t blk = s_blk + b;
                if (blk < max_num_m_blocks) {
                    expert_ids[blk] = e;
                }
            }
        }
    }

    // 5. Scatter token indices into sorted_ids
    for (int i = tid; i < numel; i += nthreads) {
        int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            int32_t pos = atomicAdd(&s_offsets[e], 1);
            if (pos < max_num_tokens_padded) {
                sorted_ids[pos] = i;
            }
        }
    }
}

extern "C" void fast_moe_align_launch(
    const int32_t* topk_ids,
    int32_t* sorted_ids,
    int32_t* expert_ids,
    int32_t* num_tokens_post_pad,
    int32_t numel,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BLOCK_THREADS = 256;
    if (num_experts <= 256) {
        fast_moe_align_kernel<256><<<1, BLOCK_THREADS, 0, stream>>>(
            topk_ids, sorted_ids, expert_ids, num_tokens_post_pad,
            numel, num_experts, block_size, max_num_tokens_padded, max_num_m_blocks);
    } else {
        fast_moe_align_kernel<512><<<1, BLOCK_THREADS, 0, stream>>>(
            topk_ids, sorted_ids, expert_ids, num_tokens_post_pad,
            numel, num_experts, block_size, max_num_tokens_padded, max_num_m_blocks);
    }
}
