// moe_kernel.cuh - standalone CUDA kernel for Qwen4-35B-A3B layer-0 MoE.
//
// Runs one full MoE FFN (router -> top-8 grouped expert GEMMs -> shared expert)
// for T tokens, directly from the UD-IQ4_XS / Q4_K / Q8_0 quantized weights
// dumped by extract_weights.py (weights/*.bin). Dequantization happens
// on-the-fly in the inner loops using the bit-exact decoders from dequant.hpp
// (ported from ggml, MIT (c) ggml-org; kvalues_iq4nl grid from ggml-common.h).
//
// Tensor layouts (verified in KERNEL.md "Expert-weight byte layout"):
//   gate/up_exps : [expert][out=512][col of in=2048], col = 8 IQ4_XS blocks
//                  = 1088 B at byte offset (e*512 + o) * 1088
//   down_exps    : [expert][out=2048][col of in=512],  col = 2 Q4_K blocks
//                  = 288 B at byte offset (e*2048 + o) * 288
//   gate/up_shexp: Q8_0 [in=2048][out=512]: out-row o = 64 blocks at o*2176
//   down_shexp   : Q8_0 [in=512][out=2048]: out-row o = 16 blocks at o*544
//   gate_inp     : F32 [in=2048][expert=256] (expert-major rows); the kernel
//                  consumes a host-prepared transpose Wt[k*256+e] for
//                  coalescing (prep is init-time, not in the timed path).
//
// Math = KERNEL.md "Exact math" (verified against captured llama.cpp tensors).
// Precision target: f32 activations + f32 accumulation vs full-float reference,
// rel-L2 < 5e-3 (tolerance fixed in KERNEL.md before any optimized run).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>
#include "dequant.hpp"   // half_to_float, kIQ4NL, get_scale_min_k4 (MOE_DEVICE mode)

#define MOE_IN   2048
#define MOE_FFN  512
#define MOE_OUT  2048
#define MOE_NE   256
#define MOE_TOPK 8
#define MOE_MAXT 2048          // max tokens per run (bucket rows / buffers)
#define MOE_WNORM_EPS 6.1e-5f  // KERNEL.md: clamp weight sum at 6.1e-5 if tiny

namespace moek {

using moe::half_to_float;
using moe::kIQ4NL;
using moe::get_scale_min_k4;

__device__ __forceinline__ float silu_f(float z) { return z / (1.0f + expf(-z)); }

// ---- block-wide reductions over 256 threads (scratch: float s[8]) -----------
__device__ __forceinline__ float block_max_256(float v, float* s) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = (threadIdx.x < 8) ? s[threadIdx.x] : -INFINITY;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o));
    if (threadIdx.x == 0) s[0] = r;
    __syncthreads();
    return s[0];
}

__device__ __forceinline__ float block_sum_256(float v, float* s) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = (threadIdx.x < 8) ? s[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    if (threadIdx.x == 0) s[0] = r;
    __syncthreads();
    return s[0];
}

// ---- router: logits + softmax + top-8 + normalized weights + grouping -------
// grid.x = ceil(T/16), block = 256 threads (one per expert).
// Wt: [MOE_IN][MOE_NE] f32, k-major (host-prepared transpose of gate_inp).
// Emits topk_ids/topk_w [T][8] and per-expert token buckets:
//   cnt[e] = number of (token,slot) pairs routed to e;
//   bucket[e*MOE_MAXT + pos] = token*8 + slot.
__global__ void moe_router_kernel(const float* __restrict__ Wt,
                                  const float* __restrict__ X, int T,
                                  int* __restrict__ topk_ids,
                                  float* __restrict__ topk_w,
                                  int* __restrict__ cnt,
                                  int* __restrict__ bucket) {
    const int tid  = threadIdx.x;            // 0..255 = expert id
    const int t0   = blockIdx.x * 16;
    const int nloc = min(16, T - t0);
    __shared__ float xs[16][128];            // x chunk (8 KB)
    __shared__ float lg[16][256];            // logits -> probs workspace (16 KB)
    __shared__ float redf[8];
    __shared__ int   reda[8];
    __shared__ int   s_id[8];
    __shared__ float s_p[8];

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;

    for (int k0 = 0; k0 < MOE_IN; k0 += 128) {
        __syncthreads();
        for (int i = tid; i < 16 * 128; i += 256) {
            const int t = i >> 7, k = i & 127;
            xs[t][k] = (t0 + t < T) ? X[(size_t)(t0 + t) * MOE_IN + k0 + k] : 0.0f;
        }
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < 128; k++) {
            const float w = __ldg(&Wt[(size_t)(k0 + k) * MOE_NE + tid]);
            #pragma unroll
            for (int t = 0; t < 16; t++) acc[t] += w * xs[t][k];
        }
        __syncthreads();
    }

    for (int t = 0; t < 16; t++) if (t0 + t < T) lg[t][tid] = acc[t];
    __syncthreads();

    for (int t = 0; t < 16 && t0 + t < T; t++) {
        // softmax over the 256 experts
        float p = block_max_256(lg[t][tid], redf);
        p = expf(lg[t][tid] - p);
        p /= block_sum_256(p, redf);
        lg[t][tid] = p;
        __syncthreads();
        // top-8 by iterative block argmax (ties -> lower expert id)
        float pv = p;
        for (int r = 0; r < MOE_TOPK; r++) {
            float q = pv; int qi = tid;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float oq = __shfl_xor_sync(0xffffffffu, q, o);
                int   oi = __shfl_xor_sync(0xffffffffu, qi, o);
                if (oq > q || (oq == q && oi < qi)) { q = oq; qi = oi; }
            }
            if ((tid & 31) == 0) { redf[tid >> 5] = q; reda[tid >> 5] = qi; }
            __syncthreads();
            if (tid < 32) {
                q  = (tid < 8) ? redf[tid] : -INFINITY;
                qi = (tid < 8) ? reda[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    float oq = __shfl_xor_sync(0xffffffffu, q, o);
                    int   oi = __shfl_xor_sync(0xffffffffu, qi, o);
                    if (oq > q || (oq == q && oi < qi)) { q = oq; qi = oi; }
                }
                if (tid == 0) { redf[0] = q; reda[0] = qi; }
            }
            __syncthreads();
            const int wi = reda[0];
            if (tid == 0) { s_id[r] = wi; s_p[r] = redf[0]; }
            if (tid == wi) pv = -INFINITY;
            __syncthreads();
        }
        if (tid == 0) {
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < MOE_TOPK; r++) sum += s_p[r];
            const float denom = fmaxf(sum, MOE_WNORM_EPS);
            const int gt = t0 + t;
            #pragma unroll
            for (int r = 0; r < MOE_TOPK; r++) {
                const int e = s_id[r];
                topk_ids[gt * MOE_TOPK + r] = e;
                topk_w[gt * MOE_TOPK + r] = s_p[r] / denom;
                const int pos = atomicAdd(&cnt[e], 1);
                bucket[(size_t)e * MOE_MAXT + pos] = gt * MOE_TOPK + r;
            }
        }
        __syncthreads();
    }
}

// ---- gate/up grouped GEMM + swiglu, scalar path -----------------------------
// grid.x = MOE_NE * rs blocks, block = 256 threads (8 warps).
// Block (e, split) computes act[t][o] = silu(gate_o . x_t) * (up_o . x_t) for
// gate/up rows o in [split*rpb, (split+1)*rpb), rpb = MOE_FFN/rs, over every
// token t routed to expert e (from the router buckets), in chunks of TC.
// IQ4_XS decode is on-the-fly: lane owns k-window [64*lane, 64*lane+64) =
// 2 x 32-value sub-blocks inside IQ4_XS block (lane>>2).
// Experts with cnt[e] >= tc_min are owned by the tensor-core kernel below and
// skipped here (tc_min = INT_MAX -> this kernel owns everything).
#define MOE_GU_TC 4
__global__ void moe_gateup_kernel(const uint8_t* __restrict__ gq,
                                  const uint8_t* __restrict__ uq,
                                  const float* __restrict__ X,
                                  const int* __restrict__ cnt,
                                  const int* __restrict__ bucket,
                                  float* __restrict__ act, int rs, int tc_min) {
    const int e     = blockIdx.x / rs;
    const int split = blockIdx.x - e * rs;
    const int n     = cnt[e];
    if (n == 0 || n >= tc_min) return;
    const int rpb  = MOE_FFN / rs;            // gate (and up) rows per block
    const int o0   = split * rpb;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float xs[MOE_GU_TC][MOE_IN];   // 32 KB

    for (int c0 = 0; c0 < n; c0 += MOE_GU_TC) {
        const int ct = min(MOE_GU_TC, n - c0);
        __syncthreads();                      // before overwriting xs
        for (int i = 0; i < ct; i++) {
            const int packed = bucket[(size_t)e * MOE_MAXT + c0 + i];
            const float* xr = X + (size_t)(packed >> 3) * MOE_IN;
            #pragma unroll
            for (int j = 0; j < 8; j++) xs[i][tid + j * 256] = xr[tid + j * 256];
        }
        __syncthreads();
        for (int r = 0; r < rpb / 8; r++) {   // 8 warps, rpb=64 -> 8 rows each
            const int o = o0 + warp + 8 * r;
            const uint8_t* grow = gq + ((size_t)e * MOE_FFN + o) * 1088;
            const uint8_t* urow = uq + ((size_t)e * MOE_FFN + o) * 1088;
            float accg[MOE_GU_TC], accu[MOE_GU_TC];
            #pragma unroll
            for (int i = 0; i < MOE_GU_TC; i++) { accg[i] = 0.f; accu[i] = 0.f; }
            const int blk = lane >> 2;            // IQ4_XS block 0..7
            const int sb0 = (lane & 3) * 2;       // first sub-block: 0,2,4,6
            const uint8_t* hdr  = grow + blk * 136;
            const uint8_t* uhdr = urow + blk * 136;
            for (int s = 0; s < 2; s++) {
                const int sb = sb0 + s;
                const uint16_t sh  = (uint16_t)(hdr[2] | (hdr[3] << 8));
                const uint16_t ush = (uint16_t)(uhdr[2] | (uhdr[3] << 8));
                // 6-bit sub-block scale: low 4 bits in scales_l, high 2 in scales_h
                const float ls  = (float)(((hdr[4 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF) |
                                        (((sh >> (2 * sb)) & 3) << 4));
                const float lsu = (float)(((uhdr[4 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF) |
                                        (((ush >> (2 * sb)) & 3) << 4));
                const float dl  = half_to_float((uint16_t)(hdr[0] | (hdr[1] << 8))) * (ls - 32.0f);
                const float dul = half_to_float((uint16_t)(uhdr[0] | (uhdr[1] << 8))) * (lsu - 32.0f);
                const uint8_t* qg = hdr + 8 + sb * 16;
                const uint8_t* qu = uhdr + 8 + sb * 16;
                const int k0 = blk * 256 + sb * 32;
                #pragma unroll
                for (int i = 0; i < MOE_GU_TC; i++) {
                    const float* xr = xs[i];
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        accg[i] += (dl * (float)kIQ4NL[qg[j] & 0xF]) * xr[k0 + j]
                                 + (dl * (float)kIQ4NL[qg[j] >> 4])  * xr[k0 + 16 + j];
                        accu[i] += (dul * (float)kIQ4NL[qu[j] & 0xF]) * xr[k0 + j]
                                 + (dul * (float)kIQ4NL[qu[j] >> 4])  * xr[k0 + 16 + j];
                    }
                }
            }
            // warp-reduce gate/up partials (butterfly: all lanes end with sums)
            float rg[MOE_GU_TC], ru[MOE_GU_TC];
            #pragma unroll
            for (int i = 0; i < MOE_GU_TC; i++) {
                float g = accg[i], u = accu[i];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    u += __shfl_xor_sync(0xffffffffu, u, o);
                }
                rg[i] = g; ru[i] = u;
            }
            if (lane < ct) {
                const int packed = bucket[(size_t)e * MOE_MAXT + c0 + lane];
                const float g = rg[lane], u = ru[lane];
                // act is per (token, slot): each token has 8 expert slots
                act[(size_t)packed * MOE_FFN + o] = silu_f(g) * u;
            }
        }
    }
}

// ---- gate/up grouped GEMM + swiglu, tensor-core path (KERNEL.md m3) --------
// Same dispatch contract as the scalar kernel above: block (e, split) owns
// rpb = MOE_FFN/8 = 64 output rows of expert e and runs ONLY when
// cnt[e] >= tc_min (scalar kernel takes the rest). Geometry is the pipe2
// winner from iq4_gemm_pipe2.cu (52.8 TF/s, 2026-12-16): BM=64 tokens x
// BN=64 rows, BK=128 k-tile, 128 threads = 4 warps in a 2x2 grid of 32x32
// warp tiles. Three deltas vs standalone pipe2:
//   (a) gate and up are FUSED - one gathered A tile feeds two B tiles
//       (IQ4_XS-decoded on the fly) and two accumulator sets; the swiglu
//       epilogue runs in registers/smem instead of a second pass;
//   (b) A is gathered from bucket-scattered fp32 X rows and rounded to fp16
//       into smem (pipe2 read pre-rounded fp16 A straight from gmem);
//   (c) single-buffered (producers then consumers, 2 barriers per k-tile).
//       Overlap/occupancy tuning is milestone 4; correctness first.
// Precision: fp16 A + fp16 W (RN) + fp32 accumulate - the exact combination
// pipe2 measured at rel-L2 2.09e-4 vs the full-float reference (gate 5e-3).
#define MOE_TC_BM 64
#define MOE_TC_BN 64
#define MOE_TC_BK 128
#define MOE_TC_LDS (MOE_TC_BK + 8)                       // 136 halves: 16B-aligned rows
#define MOE_TC_SMEM (3 * MOE_TC_BM * MOE_TC_LDS * 2)    // A + Bg + Bu = 52,224 B

// float mirror of moe::kIQ4NL (ggml kvalues_iq4nl) - identical values, skips
// the int8->float conversion per element. (Same table as iq4_gemm_pipe2.cu.)
__device__ const float kIQ4NLf[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// Decode k-tile kt (IQ4_XS block kt>>1, sub-blocks (kt&1)*4 .. +3) of 64 rows
// into buf[BN][LDS]. dr = tid>>1 (row 0..63), ds = tid&1 handles the tile's
// two sub-block pairs (64 columns each). Arithmetic identical to the scalar
// kernel's decode (same ls/dl products, RN rounding to half, packed via
// __float22half2_rn). Copied from iq4_gemm_pipe2.cu (bit-identical output).
__device__ __forceinline__ void moe_deq_tile128(const uint8_t* __restrict__ W,
                                                int bn, int kt, int rowstride,
                                                __half* __restrict__ buf, int tid) {
    const int dr = tid >> 1;
    const int ds = tid & 1;
    const uint8_t* blk = W + (size_t)(bn + dr) * rowstride
                             + (size_t)(kt >> 1) * 136;
    const uint8_t* sl = blk + 4;
    const float dv = moe::half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint32_t sh = (uint32_t)(blk[2] | (blk[3] << 8));
    __half* dst = buf + dr * MOE_TC_LDS + ds * 64;
    #pragma unroll
    for (int ib = 0; ib < 2; ib++) {
        const int ibg = (kt & 1) * 4 + ds * 2 + ib;   // global sub-block 0..7
        const int ls = ((sl[ibg >> 1] >> (4 * (ibg & 1))) & 0xf) |
                       (((sh >> (2 * ibg)) & 3) << 4);
        const float dl = dv * (float)(ls - 32);
        const uint8_t* q = blk + 8 + ibg * 16;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint8_t q0 = q[2 * i], q1 = q[2 * i + 1];
            *reinterpret_cast<__half2*>(dst + 2 * i) =
                __float22half2_rn(make_float2(dl * kIQ4NLf[q0 & 0xf],
                                              dl * kIQ4NLf[q1 & 0xf]));
            *reinterpret_cast<__half2*>(dst + 16 + 2 * i) =
                __float22half2_rn(make_float2(dl * kIQ4NLf[q0 >> 4],
                                              dl * kIQ4NLf[q1 >> 4]));
        }
        dst += 32;
    }
}

// Requires rs == 8 (rpb = 64 = BN). Dynamic smem = MOE_TC_SMEM (opt-in >48KB:
// the launcher must cudaFuncSetAttribute MaxDynamicSharedMemorySize).
__global__ void moe_gateup_tc_kernel(const uint8_t* __restrict__ gq,
                                     const uint8_t* __restrict__ uq,
                                     const float* __restrict__ X,
                                     const int* __restrict__ cnt,
                                     const int* __restrict__ bucket,
                                     float* __restrict__ act, int tc_min) {
    const int e     = blockIdx.x >> 3;          // rs = 8
    const int split = blockIdx.x & 7;
    const int n     = cnt[e];
    if (n == 0 || n < tc_min) return;
    const int o0   = split * MOE_TC_BN;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (warp >> 1) * 32;          // warp row offset (tokens)
    const int wn   = (warp & 1) * 32;           // warp col offset (out rows)

    extern __shared__ __half smem[];
    __half* As = smem;                           // [BM][LDS] gathered A tile
    __half* Bg = smem + MOE_TC_BM * MOE_TC_LDS; // [BN][LDS] gate weights
    __half* Bu = Bg + MOE_TC_BM * MOE_TC_LDS;   // [BN][LDS] up weights

    const uint8_t* gbase = gq + (size_t)e * MOE_FFN * 1088;
    const uint8_t* ubase = uq + (size_t)e * MOE_FFN * 1088;

    for (int c0 = 0; c0 < n; c0 += MOE_TC_BM) {
        const int ct = min(MOE_TC_BM, n - c0);
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
            accg[2][2], accu[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                nvcuda::wmma::fill_fragment(accg[i][j], 0.0f);
                nvcuda::wmma::fill_fragment(accu[i][j], 0.0f);
            }
        for (int kt = 0; kt < MOE_IN / MOE_TC_BK; kt++) {
            // ---- producers: gather A tile (fp32->fp16) + decode gate/up B
            {   // A: 2 threads per token row, 64 contiguous f32 each (16x f4)
                const int i = tid >> 1, j0 = (tid & 1) * 64;
                __half* dst = As + i * MOE_TC_LDS + j0;
                if (i < ct) {
                    const int packed = bucket[(size_t)e * MOE_MAXT + c0 + i];
                    const float* xr = X + (size_t)(packed >> 3) * MOE_IN
                                          + kt * MOE_TC_BK + j0;
                    #pragma unroll
                    for (int v = 0; v < 16; v++) {
                        const float4 f = *reinterpret_cast<const float4*>(xr + 4 * v);
                        dst[4 * v + 0] = __float2half(f.x);
                        dst[4 * v + 1] = __float2half(f.y);
                        dst[4 * v + 2] = __float2half(f.z);
                        dst[4 * v + 3] = __float2half(f.w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 64; j++) dst[j] = __float2half(0.f);
                }
            }
            moe_deq_tile128(gbase, o0, kt, 1088, Bg, tid);
            moe_deq_tile128(ubase, o0, kt, 1088, Bu, tid);
            __syncthreads();
            // ---- consumers: mma (A shared by gate and up)
            #pragma unroll
            for (int kk = 0; kk < MOE_TC_BK; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16,
                                       __half, nvcuda::wmma::row_major> af[2];
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16,
                                       __half, nvcuda::wmma::col_major> bfg[2], bfu[2];
                nvcuda::wmma::load_matrix_sync(af[0], As + (wm      ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(af[1], As + (wm + 16 ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bfg[0], Bg + (wn      ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bfg[1], Bg + (wn + 16 ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bfu[0], Bu + (wn      ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bfu[1], Bu + (wn + 16 ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                #pragma unroll
                for (int i = 0; i < 2; i++)
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        nvcuda::wmma::mma_sync(accg[i][j], af[i], bfg[j], accg[i][j]);
                        nvcuda::wmma::mma_sync(accu[i][j], af[i], bfu[j], accu[i][j]);
                    }
            }
            __syncthreads();
        }
        // ---- epilogue: swiglu. Frags -> smem scratch (A/Bg regions, now
        // free: 64x68 f32 = 17,408 B each, exact fit), then scatter to act.
        float* gs = reinterpret_cast<float*>(As);
        float* us = reinterpret_cast<float*>(Bg);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                nvcuda::wmma::store_matrix_sync(
                    gs + (wm + i * 16) * 68 + wn + j * 16,
                    accg[i][j], 68, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(
                    us + (wm + i * 16) * 68 + wn + j * 16,
                    accu[i][j], 68, nvcuda::wmma::mem_row_major);
            }
        __syncthreads();
        for (int idx = tid; idx < MOE_TC_BM * MOE_TC_BN; idx += 128) {
            const int r = idx >> 6, c = idx & 63;
            if (r < ct) {
                const int packed = bucket[(size_t)e * MOE_MAXT + c0 + r];
                const float g = gs[r * 68 + c], u = us[r * 68 + c];
                act[(size_t)packed * MOE_FFN + o0 + c] = silu_f(g) * u;
            }
        }
        __syncthreads();   // scratch/As reused by the next token chunk
    }
}

// ---- down-projection grouped GEMM + weighted scatter-add, scalar path --------
// grid.x = MOE_NE * rs blocks, block = 256 threads. Block (e, split) computes
// moe[t][o] += wnorm[t,slot(e,t)] * (down_o . act_t) for out-rows o of expert
// e's 2048-wide down proj. Q4_K row = 288 B (2 blocks); lane owns 16 k-elems
// [16*lane, 16*lane+16) -> one 64-elem chunk half.
// Experts with cnt[e] >= tc_min are owned by the tensor-core kernel below and
// skipped here (tc_min = INT_MAX -> this kernel owns everything).
#define MOE_DN_TC 8
__global__ void moe_down_kernel(const uint8_t* __restrict__ dq,
                                const float* __restrict__ act,
                                const float* __restrict__ topk_w,
                                const int* __restrict__ cnt,
                                const int* __restrict__ bucket,
                                float* __restrict__ moe, int rs, int tc_min) {
    const int e     = blockIdx.x / rs;
    const int split = blockIdx.x - e * rs;
    const int n     = cnt[e];
    if (n == 0 || n >= tc_min) return;
    const int rows = MOE_OUT / rs;             // out-rows per block (256 for rs=8)
    const int o0   = split * rows;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float as[MOE_DN_TC][MOE_FFN];   // 16 KB

    const int lb    = lane >> 4;               // Q4_K block 0/1 (elems 0-255/256-511)
    const int chunk = (lane & 15) >> 2;        // 64-elem chunk within block
    const int pos16 = (lane & 3) * 16;         // position within chunk
    const bool  hi  = pos16 >= 32;             // high-nibble half?

    for (int c0 = 0; c0 < n; c0 += MOE_DN_TC) {
        const int ct = min(MOE_DN_TC, n - c0);
        __syncthreads();
        for (int i = 0; i < ct; i++) {
            const int packed = bucket[(size_t)e * MOE_MAXT + c0 + i];
            const float* ar = act + (size_t)packed * MOE_FFN;   // per (token, slot)
            #pragma unroll
            for (int j = 0; j < 2; j++) as[i][tid + j * 256] = ar[tid + j * 256];
        }
        __syncthreads();
        for (int r = 0; r < rows / 8; r++) {   // 8 warps, rows=256 -> 32 each
            const int o = o0 + warp + 8 * r;
            const uint8_t* rowb = dq + ((size_t)e * MOE_OUT + o) * 288 + lb * 144;
            const float d    = half_to_float((uint16_t)(rowb[0] | (rowb[1] << 8)));
            const float dmin = half_to_float((uint16_t)(rowb[2] | (rowb[3] << 8)));
            uint8_t sc, mn;
            get_scale_min_k4(2 * chunk + (hi ? 1 : 0), rowb + 4, sc, mn);
            const float dsc = d * (float)sc, dmn = dmin * (float)mn;
            const uint8_t* qp = rowb + 16 + 32 * chunk + (hi ? pos16 - 32 : pos16);
            float acc[MOE_DN_TC];
            #pragma unroll
            for (int i = 0; i < MOE_DN_TC; i++) acc[i] = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                const int code = hi ? (qp[j] >> 4) : (qp[j] & 0xF);
                const float v = dsc * (float)code - dmn;
                #pragma unroll
                for (int i = 0; i < MOE_DN_TC; i++) acc[i] += v * as[i][16 * lane + j];
            }
            #pragma unroll
            for (int i = 0; i < MOE_DN_TC; i++) {
                float s = acc[i];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0 && i < ct) {
                    const int packed = bucket[(size_t)e * MOE_MAXT + c0 + i];
                    const int t = packed >> 3, slot = packed & 7;
                    atomicAdd(&moe[(size_t)t * MOE_OUT + o],
                              topk_w[(size_t)t * MOE_TOPK + slot] * s);
                }
            }
        }
    }
}

// ---- down-projection grouped GEMM + weighted scatter-add, tensor-core path ---
// Same dispatch contract as moe_gateup_tc_kernel: block (e, split) owns 64
// output rows (MOE_OUT/64 = 32 splits) of expert e and runs only when
// cnt[e] >= tc_min (scalar kernel takes the rest). Geometry mirrors the
// gate/up TC kernel (BM=64 tokens x BN=64 rows, BK=128, 128 threads = 4 warps
// in a 2x2 grid) with a single Q4_K-decoded B matrix. K = MOE_FFN = 512 -> 4
// k-tiles. smem = A + B = 2*64*136 halves = 34,816 B < 48 KB: no
// cudaFuncSetAttribute opt-in needed.
#define MOE_DN_TC_SMEM (2 * MOE_TC_BM * MOE_TC_LDS * 2)

// Decode k-tile kt of 64 Q4_K rows into buf[BN][LDS]. A row (288 B) is 2 Q4_K
// blocks of 144 B: d half [0:2], dmin half [2:4], 12 B scales [4:16], then per
// 64-elem chunk c a 32 B nibble window at [16 + 32*c]: low nibbles = elems
// 0..31 (sub-block 2c), high nibbles = elems 32..63 (sub-block 2c+1). Thread
// (dr, ds) decodes row dr's 64-elem half: window chunk c = 2*(kt&1) + ds,
// sub-blocks s = 4*(kt&1) + 2*ds + ib. Arithmetic mirrors the scalar kernel's
// decode exactly (dsc*code - dmn in fp32, RN rounding to half).
__device__ __forceinline__ void moe_deq_tile128_q4k(const uint8_t* __restrict__ W,
                                                     int bn, int kt, int rowstride,
                                                     __half* __restrict__ buf, int tid) {
    const int dr = tid >> 1;                       // row 0..63
    const int ds = tid & 1;                      // which 64-elem half of the tile
    const uint8_t* rowb = W + (size_t)(bn + dr) * rowstride
                             + (size_t)(kt >> 1) * 144;
    const float dv    = moe::half_to_float((uint16_t)(rowb[0] | (rowb[1] << 8)));
    const float dmnf  = moe::half_to_float((uint16_t)(rowb[2] | (rowb[3] << 8)));
    const uint8_t* q  = rowb + 16 + 32 * (2 * (kt & 1) + ds);  // 32-byte window
    __half* dst = buf + dr * MOE_TC_LDS + ds * 64;
    #pragma unroll
    for (int ib = 0; ib < 2; ib++) {
        const int sb = 4 * (kt & 1) + 2 * ds + ib;   // Q4_K sub-block 0..7
        uint8_t sc, mn;
        get_scale_min_k4(sb, rowb + 4, sc, mn);
        const float dsc = dv * (float)sc, dmn = dmnf * (float)mn;
        #pragma unroll
        for (int j = 0; j < 32; j += 2) {
            const float v0 = dsc * (float)(ib ? (q[j] >> 4) : (q[j] & 0xF)) - dmn;
            const float v1 = dsc * (float)(ib ? (q[j+1] >> 4) : (q[j+1] & 0xF)) - dmn;
            *reinterpret_cast<__half2*>(dst + ib * 32 + j) =
                __float22half2_rn(make_float2(v0, v1));
        }
    }
}

__global__ void moe_down_tc_kernel(const uint8_t* __restrict__ dq,
                                   const float* __restrict__ act,
                                   const float* __restrict__ topk_w,
                                   const int* __restrict__ cnt,
                                   const int* __restrict__ bucket,
                                   float* __restrict__ moe, int tc_min) {
    const int e     = blockIdx.x >> 5;          // rs = 32 splits of 64 rows
    const int split = blockIdx.x & 31;
    const int n     = cnt[e];
    if (n == 0 || n < tc_min) return;
    const int o0   = split * MOE_TC_BN;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (warp >> 1) * 32;             // warp row offset (tokens)
    const int wn   = (warp & 1) * 32;              // warp col offset (out rows)

    extern __shared__ __half smem[];
    __half* As = smem;                             // [BM][LDS] gathered act tile
    __half* Bs = As + MOE_TC_BM * MOE_TC_LDS;     // [BN][LDS] down weights

    const uint8_t* dbase = dq + (size_t)e * MOE_OUT * 288;

    for (int c0 = 0; c0 < n; c0 += MOE_TC_BM) {
        const int ct = min(MOE_TC_BM, n - c0);
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);
        for (int kt = 0; kt < MOE_FFN / MOE_TC_BK; kt++) {
            {   // A gather: 2 threads per token row, 64 contiguous f32 each
                const int i = tid >> 1, j0 = (tid & 1) * 64;
                __half* dst = As + i * MOE_TC_LDS + j0;
                if (i < ct) {
                    const int packed = bucket[(size_t)e * MOE_MAXT + c0 + i];
                    const float* ar = act + (size_t)packed * MOE_FFN
                                      + kt * MOE_TC_BK + j0;
                    #pragma unroll
                    for (int v = 0; v < 16; v++) {
                        const float4 f = *reinterpret_cast<const float4*>(ar + 4 * v);
                        dst[4 * v + 0] = __float2half(f.x);
                        dst[4 * v + 1] = __float2half(f.y);
                        dst[4 * v + 2] = __float2half(f.z);
                        dst[4 * v + 3] = __float2half(f.w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 64; j++) dst[j] = __float2half(0.f);
                }
            }
            moe_deq_tile128_q4k(dbase, o0, kt, 288, Bs, tid);
            __syncthreads();
            // ---- consumers: mma (B col-major = out-row-major weights)
            #pragma unroll
            for (int kk = 0; kk < MOE_TC_BK; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16,
                                       __half, nvcuda::wmma::row_major> af[2];
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16,
                                       __half, nvcuda::wmma::col_major> bf[2];
                nvcuda::wmma::load_matrix_sync(af[0], As + (wm      ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(af[1], As + (wm + 16 ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bf[0], Bs + (wn      ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                nvcuda::wmma::load_matrix_sync(bf[1], Bs + (wn + 16 ) * MOE_TC_LDS + kk, MOE_TC_LDS);
                #pragma unroll
                for (int i = 0; i < 2; i++)
                    #pragma unroll
                    for (int j = 0; j < 2; j++)
                        nvcuda::wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            __syncthreads();
        }
        // ---- epilogue: frags -> smem scratch (A region, now free: 64x68 f32
        // = 17,408 B, exact fit), then weighted scatter-add into moe.
        float* scr = reinterpret_cast<float*>(As);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                nvcuda::wmma::store_matrix_sync(
                    scr + (wm + i * 16) * 68 + wn + j * 16,
                    acc[i][j], 68, nvcuda::wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < MOE_TC_BM * MOE_TC_BN; idx += 128) {
            const int r = idx >> 6, c = idx & 63;
            if (r < ct) {
                const int packed = bucket[(size_t)e * MOE_MAXT + c0 + r];
                const int t = packed >> 3, slot = packed & 7;
                atomicAdd(&moe[(size_t)t * MOE_OUT + o0 + c],
                          topk_w[(size_t)t * MOE_TOPK + slot] * scr[r * 68 + c]);
            }
        }
        __syncthreads();   // scratch/As reused by the next token chunk
    }
}

// ---- shared expert + final add -------------------------------------------------
// grid.x = ceil(T / MOE_SH_BT), block = 256 threads. Per block: g[t] gate,
// act_sh = silu(Gs x) * (Us x), out[t] = moe[t] + g[t] * (Ds act_sh).
// Q8_0 decoded on the fly (Gs/Us rows 2176 B, Ds rows 544 B).
#define MOE_SH_BT 4
__global__ void moe_shared_kernel(const float* __restrict__ X,
                                  const uint8_t* __restrict__ Gs,
                                  const uint8_t* __restrict__ Us,
                                  const uint8_t* __restrict__ Ds,
                                  const float* __restrict__ wsh,
                                  const float* __restrict__ moe,
                                  float* __restrict__ out, int T) {
    const int t0   = blockIdx.x * MOE_SH_BT;
    const int nt   = min(MOE_SH_BT, T - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float xs[MOE_SH_BT][MOE_IN];    // 32 KB
    __shared__ float ash[MOE_SH_BT][MOE_FFN];  // 8 KB
    __shared__ float gs[MOE_SH_BT];
    __shared__ float redf[8];

    #pragma unroll
    for (int i = 0; i < MOE_SH_BT; i++)
        if (i < nt) {
            const float* xr = X + (size_t)(t0 + i) * MOE_IN;
            #pragma unroll
            for (int j = 0; j < 8; j++) xs[i][tid + j * 256] = xr[tid + j * 256];
        }
    __syncthreads();

    // g[t] = sigmoid(wsh . x_t)
    for (int i = 0; i < nt; i++) {
        float p = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) p += __ldg(&wsh[tid + j * 256]) * xs[i][tid + j * 256];
        p = block_sum_256(p, redf);
        if (tid == 0) gs[i] = 1.0f / (1.0f + expf(-p));
        __syncthreads();
    }

    // phase 1: act_sh[i][o] = silu(Gs_o . x_i) * (Us_o . x_i)
    for (int oo = 0; oo < MOE_FFN; oo += 8) {
        const int o = oo + warp;
        float accg[MOE_SH_BT], accu[MOE_SH_BT];
        #pragma unroll
        for (int i = 0; i < MOE_SH_BT; i++) { accg[i] = 0.f; accu[i] = 0.f; }
        const uint8_t* gb = Gs + (size_t)o * 2176 + lane * 68;   // 2 Q8 blocks
        const uint8_t* ub = Us + (size_t)o * 2176 + lane * 68;
        #pragma unroll
        for (int b2 = 0; b2 < 2; b2++) {
            const float dg = half_to_float((uint16_t)(gb[b2 * 34] | (gb[b2 * 34 + 1] << 8)));
            const float du = half_to_float((uint16_t)(ub[b2 * 34] | (ub[b2 * 34 + 1] << 8)));
            #pragma unroll
            for (int q = 0; q < 32; q++) {
                const int k = 64 * lane + b2 * 32 + q;
                const float vg = dg * (float)(int)(int8_t)gb[b2 * 34 + 2 + q];
                const float vu = du * (float)(int)(int8_t)ub[b2 * 34 + 2 + q];
                #pragma unroll
                for (int i = 0; i < MOE_SH_BT; i++) {
                    accg[i] += vg * xs[i][k];
                    accu[i] += vu * xs[i][k];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < MOE_SH_BT; i++) {
            float g = accg[i], u = accu[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                g += __shfl_xor_sync(0xffffffffu, g, off);
                u += __shfl_xor_sync(0xffffffffu, u, off);
            }
            if (lane == i && i < nt) ash[i][o] = silu_f(g) * u;
        }
    }
    __syncthreads();

    // phase 2: out[t][o2] = moe[t][o2] + g[t] * (Ds_o2 . act_sh_t)
    for (int r = 0; r < MOE_OUT / 8; r++) {
        const int o2 = warp + 8 * r;
        const uint8_t* db = Ds + (size_t)o2 * 544 + (lane >> 1) * 34;
        const float d = half_to_float((uint16_t)(db[0] | (db[1] << 8)));
        float acc[MOE_SH_BT];
        #pragma unroll
        for (int i = 0; i < MOE_SH_BT; i++) acc[i] = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            const float v = d * (float)(int)(int8_t)db[2 + (lane & 1) * 16 + j];
            #pragma unroll
            for (int i = 0; i < MOE_SH_BT; i++) acc[i] += v * ash[i][16 * lane + j];
        }
        #pragma unroll
        for (int i = 0; i < MOE_SH_BT; i++) {
            float s = acc[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == i && i < nt)
                out[(size_t)(t0 + i) * MOE_OUT + o2] =
                    moe[(size_t)(t0 + i) * MOE_OUT + o2] + gs[i] * s;
        }
    }
}

} // namespace moek