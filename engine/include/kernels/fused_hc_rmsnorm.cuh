#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace njn::kernels {

// Standard ggml-compatible Q8_1 block (32 elements -> 36 bytes: half2 d/s + 32x int8)
struct alignas(4) BlockQ8_1 {
    half2 ds;          // x = scale (d), y = sum (s)
    int8_t qs[32];
};

// Fuses:
// 1. Residual add: x_out[k, d] = residual[k, d] + delta[k, d]
// 2. Inline Hyper-Connection projection (register-resident)
// 3. RMSNorm across hidden_dim
// 4. Direct Q8_1 side-output write (eliminates standalone quantize_q8_1 kernel)
template <int HIDDEN_DIM, int HC_STREAMS = 4>
__global__ void fused_residual_hc_rmsnorm_q8_1_kernel(
    half* __restrict__ residual_streams,       // [K, HC_STREAMS, HIDDEN_DIM]
    const half* __restrict__ branch_delta,     // [K, HIDDEN_DIM]
    const half* __restrict__ hc_alpha_beta,    // [HC_STREAMS, HC_STREAMS + 1]
    const half* __restrict__ norm_weight,      // [HIDDEN_DIM]
    BlockQ8_1* __restrict__ out_q8_1,          // [K, HIDDEN_DIM / 32]
    half* __restrict__ out_fp16,               // Optional FP16 side-output [K, HIDDEN_DIM]
    float eps,
    int active_k
) {
    const int token_idx = blockIdx.x;
    if (token_idx >= active_k) return;

    const int tid = threadIdx.x;
    constexpr int BLOCK_THREADS = 256;
    constexpr int ELEMS_PER_THREAD = HIDDEN_DIM / BLOCK_THREADS;

    __shared__ float s_sum_sq[BLOCK_THREADS / 32];
    float local_sq = 0.0f;
    float normed_vals[ELEMS_PER_THREAD];

    // 1. Fold Hyper-Connection stream mixing + residual update in registers
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        const int col = tid * ELEMS_PER_THREAD + i;
        float delta = __half2float(branch_delta[token_idx * HIDDEN_DIM + col]);

        float mixed = 0.0f;
        #pragma unroll
        for (int s = 0; s < HC_STREAMS; ++s) {
            float r_val = __half2float(
                residual_streams[(token_idx * HC_STREAMS + s) * HIDDEN_DIM + col]
            );
            float h_weight = __half2float(hc_alpha_beta[s]);
            float updated_r = r_val + h_weight * delta;
            residual_streams[(token_idx * HC_STREAMS + s) * HIDDEN_DIM + col] =
                __float2half(updated_r);
            mixed += __half2float(hc_alpha_beta[HC_STREAMS + s]) * updated_r;
        }

        normed_vals[i] = mixed;
        local_sq += mixed * mixed;
    }

    // 2. Warp + block reduction for RMSNorm inverse scale
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq += __shfl_down_sync(0xffffffff, local_sq, offset);
    }
    if ((tid & 31) == 0) {
        s_sum_sq[tid >> 5] = local_sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (tid < (BLOCK_THREADS / 32)) {
        total_sq = s_sum_sq[tid];
    }
    #pragma unroll
    for (int offset = (BLOCK_THREADS / 64); offset > 0; offset >>= 1) {
        total_sq += __shfl_down_sync(0xffffffff, total_sq, offset);
    }
    __shared__ float s_inv_rms;
    if (tid == 0) {
        s_inv_rms = rsqrtf(total_sq / static_cast<float>(HIDDEN_DIM) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;

    // 3. Apply norm_weight and emit Q8_1 side-output directly from registers
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        const int col = tid * ELEMS_PER_THREAD + i;
        float val = normed_vals[i] * inv_rms * __half2float(norm_weight[col]);
        normed_vals[i] = val;
        if (out_fp16 != nullptr) {
            out_fp16[token_idx * HIDDEN_DIM + col] = __float2half(val);
        }
    }

    // Group 32 consecutive elements across adjacent threads to pack BlockQ8_1
    const int q_block_idx = tid / (32 / ELEMS_PER_THREAD);
    const int sub_lane = tid % (32 / ELEMS_PER_THREAD);
    const unsigned sub_mask = ((1u << (32 / ELEMS_PER_THREAD)) - 1u)
                              << ((tid & 31) - sub_lane);

    float amax = 0.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        amax = fmaxf(amax, fabsf(normed_vals[i]));
        sum += normed_vals[i];
    }

    #pragma unroll
    for (int offset = (16 / ELEMS_PER_THREAD); offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, offset));
        sum += __shfl_xor_sync(sub_mask, sum, offset);
    }

    const float d = amax / 127.0f;
    const float inv_d = (d != 0.0f) ? (127.0f / amax) : 0.0f;

    BlockQ8_1* dst_block = &out_q8_1[token_idx * (HIDDEN_DIM / 32) + q_block_idx];
    if (sub_lane == 0) {
        dst_block->ds = __floats2half2_rn(d, sum);
    }
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int q = __float2int_rn(normed_vals[i] * inv_d);
        dst_block->qs[sub_lane * ELEMS_PER_THREAD + i] =
            static_cast<int8_t>(max(-127, min(127, q)));
    }
}

} // namespace njn::kernels
