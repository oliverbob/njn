// seppia_q8_gemv.cuh — port of seppia's dense decode GEMV path (q8 activations
// x symmetric-q8 weights, dp4a) for Qwen4-35B-A3B on sm_89.
//
// Provenance (~/repo/seppia @ 661ae11, sfumato-ai/seppia):
//   src/kernels/dense/gemv_q8_quant.cu:19-35       quantize_x_q8_1_flat_kernel (exact port)
//   src/kernels/dense/weight_tile_dp4a.cuh:105-137 quantize_f32_warp32 / quantize_x32_warp (exact ports)
//   src/kernels/dense/gemv_dp4a.cu:92-161          gemv_dp4a_kernel structure (ported; see deviations)
//   src/kernels/dense/gemv_dp4a.cu:117-211         dot256_dp4a q8_0 branch (dp4a inner loop, ported)
//   src/kernels/common/convert.cuh:235-253         warp_reduce_sum / warp_reduce_max (exact ports)
//
// Why this kernel exists: the fork's Q8_0 MMVQ path launches one separate
// quantize_q8_1 kernel per dense matmul (~453/token, 0.47 ms/token in the
// window-10 trace). Seppia quantizes each activation ONCE into a q8 scratch
// (prologue kernel below) and every consumer GEMV reads the pre-quantized
// input — the quantize class dies with the consumer count. SEPIA_PORT_PLAN.md
// ("Consolidated read") names this the next concrete kernel port.
//
// Deviations from seppia (all deliberate; see KERNEL.md):
//   1. Weight layout: natural row-major [row][col] int8 + per-32-block fp16
//      scale array, instead of seppia's repacked 256-col chunk-interleaved
//      layout (theirs exists to feed their shuffle-gather loader; the dp4a
//      inner math is identical).
//   2. Epilogue: direct store instead of seppia's templated fused epilogues
//      (silu/swiglu/gated-mix are follow-up ports; the store point is the
//      hook where they land).
//   3. No PDL / L2-policy arguments (PDL is inert on sm_89 for both engines;
//      L2 evict hints measured <=1% and withdrawn — RESEARCH_REVIEW.md).
//
// Semantics (verified against the seppia source line-for-line):
//   activation quant (per 32-col block, one warp): amax = max|x|;
//     d = amax/127; q = clamp(round(x*127/amax), -127, 127); 8 int32 words
//     per block, word w packs activations 4w..4w+3 (little-endian bytes).
//   weight quant (CPU side, mirrors their repack): d = amax/127 stored fp16;
//     q = clamp(round(w/d), -127, 127).
//   GEMV: lane L of a warp owns block sb = L>>2 of each 256-col chunk and
//     word-pair q = L&3 (activations 8q..8q+7 of that block);
//     acc += (d_w * d_x) * (dp4a(w0, a0) + dp4a(w1, a1));
//     warp butterfly reduce; optional WARPS_PER_ROW split with smem reduce.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace njn_dense {

#define NJN_DENSE_CUDA_CHECK(call)                                                 \
    do {                                                                           \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(err__) \
                                     + " at " __FILE__ ":" + std::to_string(__LINE__)); \
        }                                                                          \
    } while (0)

// ── warp primitives (exact ports: convert.cuh group_reduce_sum / warp_reduce_max) ──

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// ── activation quantization (exact ports: weight_tile_dp4a.cuh:105-137) ───────

// One warp quantizes one 32-element block: lane i holds x[i], produces the
// per-block scale d and packs 4 lanes' q values per int32 word (word w =
// activations 4w..4w+3, little-endian). NeedsSum additionally writes
// d * sum(q) (seppia uses it for silu-family epilogues; unused here).
template <bool NeedsSum>
__device__ __forceinline__ void quantize_f32_warp32(float xf, int32_t* dst_qs, float& dst_d,
                                                    float* dst_s, int lane) {
    const float amax = warp_reduce_max(fabsf(xf));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if constexpr (NeedsSum) {
        const float qsum = warp_reduce_sum(static_cast<float>(q));
        if (lane == 0) *dst_s = d * qsum;
    }
    if (lane == 0) dst_d = d;
}

template <bool NeedsSum>
__device__ __forceinline__ void quantize_x32_warp(const __nv_bfloat16* x_ptr, int32_t* dst_qs,
                                                  float& dst_d, float* dst_s, int lane) {
    quantize_f32_warp32<NeedsSum>(__bfloat162float(__ldg(x_ptr + lane)), dst_qs, dst_d, dst_s,
                                   lane);
}

// ── prologue kernel (exact port: gemv_q8_quant.cu:19-35) ─────────────────────
// bf16 activations [m_rows][cols] -> q8_1 scratch: qs [(m_rows*nblocks)][8]
// int32 words, ds [m_rows*nblocks] float2 (d, optional sum). 4 warps per CTA.

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_kernel(const __nv_bfloat16* __restrict__ x, int m_rows, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_rows * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

// ── GEMV kernel (ported: gemv_dp4a.cu gemv_dp4a_kernel + dot256_dp4a q8_0) ───
// Weights: symmetric q8, row-major. wq [rows][cols] int8; wd [rows][cols/32]
// fp16 per-block scales. Activations: prologue output, xq [M][nblocks][8]
// int32, xd [M][nblocks] float2. Output: out [rows][M] fp32.
//
// Work partition (as seppia): one warp per output row (or WARPS_PER_ROW warps
// splitting the column chunks); within a 256-col chunk, lane L owns block
// sb = L>>2 and word pair q = L&3, i.e. activations 8q..8q+7 of that block,
// matched by weight bytes 8q..8q+7 — two dp4a per (row, m, chunk).

template <int M, int WARPS_PER_ROW>
__global__ void __launch_bounds__(256, (M <= 3 ? 4 : 3))
gemv_q8_dp4a_kernel(int rows, int cols, int nblocks,
                     const int8_t* __restrict__ wq, const __half* __restrict__ wd,
                     const int32_t* __restrict__ xq, const float2* __restrict__ xd,
                     float* __restrict__ out) {
    static_assert(WARPS_PER_ROW == 1 || WARPS_PER_ROW == 2 || WARPS_PER_ROW == 4 ||
                  WARPS_PER_ROW == 8);
    constexpr int k_rows_per_cta = 8 / WARPS_PER_ROW;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = warp / WARPS_PER_ROW;
    const int sk = warp % WARPS_PER_ROW;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < rows;
    const int sb = lane >> 2;  // 32-col block within the 256-col chunk
    const int q = lane & 3;    // word pair within the block (8 activations)

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const int nchunks = cols >> 8;  // cols must be a multiple of 256
        const int8_t* wrow = wq + static_cast<std::size_t>(row) * cols;
        const __half* wdrow = wd + static_cast<std::size_t>(row) * nblocks;

        for (int chunk = sk; chunk < nchunks; chunk += WARPS_PER_ROW) {
            const int gb = chunk * 8 + sb;  // global 32-col block index
            // 8 weight bytes: block sb, activations 8q..8q+7
            const uint2 wv = *reinterpret_cast<const uint2*>(
                wrow + static_cast<std::size_t>(chunk) * 256 + sb * 32 + q * 8);
            const int32_t w0 = static_cast<int32_t>(wv.x);
            const int32_t w1 = static_cast<int32_t>(wv.y);
            const float d_w = __half2float(wdrow[gb]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const int2 xv = *reinterpret_cast<const int2*>(
                    xq + (static_cast<std::size_t>(m) * nblocks + gb) * 8 + q * 2);
                const int dp = __dp4a(w0, xv.x, __dp4a(w1, xv.y, 0));
                const float d_x = xd[static_cast<std::size_t>(m) * nblocks + gb].x;
                acc[m] = fmaf(d_w * d_x, static_cast<float>(dp), acc[m]);
            }
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        if (!valid) return;
        // all lanes reduce (full-mask shuffles); only lane 0 stores — as in
        // seppia's gemv_dp4a_kernel epilogue
        float v[M];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
                out[static_cast<std::size_t>(row) * M + m] = v[m];
        }
    } else {
        // same cross-warp reduce as gemv_dp4a_kernel (all threads reach the
        // barrier; invalid rows contribute zeros and are skipped at store)
        __shared__ float sm_red[k_rows_per_cta][WARPS_PER_ROW][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[lr][sk][m] = valid ? part : 0.0f;
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
            const int r = static_cast<int>(threadIdx.x);
            const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
            if (out_row < rows) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < WARPS_PER_ROW; ++k) s += sm_red[r][k][m];
                    out[static_cast<std::size_t>(out_row) * M + m] = s;
                }
            }
        }
    }
}

// ── host launchers ───────────────────────────────────────────────────────────

// bf16 activations [m][cols] -> q8_1 scratch (qs/ds sized m*cols/32).
inline void quantize_x_q8_1(const __nv_bfloat16* x, int m, int cols, int32_t* qs, float2* ds,
                            cudaStream_t stream = nullptr) {
    if (cols % 32 != 0) throw std::invalid_argument("cols must be a multiple of 32");
    const int nblocks = cols >> 5;
    const int grid = (m * nblocks + 3) / 4;
    quantize_x_q8_1_flat_kernel<false><<<grid, 128, 0, stream>>>(x, m, cols, nblocks, qs, ds);
    NJN_DENSE_CUDA_CHECK(cudaGetLastError());
}

template <int M, int WARPS_PER_ROW = 1>
inline void gemv_q8_dp4a(int rows, int cols, const int8_t* wq, const __half* wd,
                         const int32_t* xq, const float2* xd, float* out,
                         cudaStream_t stream = nullptr) {
    if (cols % 256 != 0) throw std::invalid_argument("cols must be a multiple of 256");
    constexpr int k_rows_per_cta = 8 / WARPS_PER_ROW;
    const int grid = (rows + k_rows_per_cta - 1) / k_rows_per_cta;
    gemv_q8_dp4a_kernel<M, WARPS_PER_ROW><<<grid, 256, 0, stream>>>(
        rows, cols, cols >> 5, wq, wd, xq, xd, out);
    NJN_DENSE_CUDA_CHECK(cudaGetLastError());
}

// Convenience: pick warps-per-row by row length (seppia uses 1 warp for short
// rows, more for long ones; threshold mirrors their WarpsPerRow selection).
template <int M>
inline void gemv_q8_dp4a_auto(int rows, int cols, const int8_t* wq, const __half* wd,
                              const int32_t* xq, const float2* xd, float* out,
                              cudaStream_t stream = nullptr) {
    if (cols >= 2048) {
        gemv_q8_dp4a_kernel<M, 2><<<(rows + 3) / 4, 256, 0, stream>>>(
            rows, cols, cols >> 5, wq, wd, xq, xd, out);
    } else {
        gemv_q8_dp4a_kernel<M, 1><<<rows, 256, 0, stream>>>(
            rows, cols, cols >> 5, wq, wd, xq, xd, out);
    }
    NJN_DENSE_CUDA_CHECK(cudaGetLastError());
}

}  // namespace njn_dense