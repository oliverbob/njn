// iq4_gemm_pipe.cu - Milestone 2, iteration 2 (see KERNEL.md):
// Same GEMM shape, weights, and correctness gate as iq4_gemm.cu (naive),
// but software-pipelined:
//   (a) double-buffered smem; per k-tile the loop issues mma(tile t) BEFORE
//       dequant(tile t+1), so tensor-core work and dequant ALU work overlap
//       (the naive kernel serializes them behind two barriers per tile);
//   (b) BN=32 (was 64) so the double buffer fits 3 CTAs/SM (33 KB each,
//       no >48 KB opt-in needed) and per-thread dequant work halves;
//   (c) half2-packed smem stores (16 x 4B stores per 32-value sub-block
//       instead of 32 x 2B) and a float LUT (no per-value I2F).
// Numerics are bit-identical to the naive kernel: same dl*(float)kIQ4NL
// products, same __float2half RN rounding, just packed two-at-a-time.
// Still NOT Marlin-style register-fragment dequant (no smem B staging for
// mma) - that remains the next step if this plateau below tc_probe.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_89 iq4_gemm_pipe.cu -o iq4_gemm_pipe
// Run:   ./iq4_gemm_pipe [replicas] [weights-dir]
#define MOE_DEVICE 1
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include "dequant.hpp"

#define CU(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, #e, \
            cudaGetErrorString(_e)); exit(1); } } while (0)

using namespace nvcuda;

#define BM 64
#define BN 32
#define BK 256              // one full IQ4_XS block per row per k-tile
#define LDS (BK + 8)        // smem row stride (halves); 16B-aligned rows
#define TILE_HALVES (BN * LDS)
#define SMEM_BYTES (2 * TILE_HALVES * (int)sizeof(__half))   // 33,792 B

// float mirror of moe::kIQ4NL (ggml kvalues_iq4nl) - exact same values,
// skips the int8->float conversion per element.
__device__ const float kIQ4NLf[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

__global__ void iq4_gemm_pipe(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                              float* __restrict__ C, int M, int N, int K, int rowstride) {
    extern __shared__ __half smem[];              // [2][BN][LDS]
    __half* bufs[2] = { smem, smem + TILE_HALVES };
    const int bn   = blockIdx.x * BN;
    const int bm   = blockIdx.y * BM;
    const int z    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (warp >> 1) * 32;           // warp row offset (0 or 32)
    const int wn   = (warp & 1) * 16;            // warp col offset (0 or 16)
    const int nkt  = K / BK;

    // dequant assignment: 4 threads per row, 2 of the 8 IQ4 sub-blocks each
    const int dr = tid >> 2;                     // row in tile, 0..31
    const int ds = tid & 3;                      // sub-block quarter, 0..3

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][1];
    #pragma unroll
    for (int i = 0; i < 2; i++) wmma::fill_fragment(acc[i][0], 0.0f);

    // prologue: decode tile 0 into buffer 0
    {
        const uint8_t* blk = W + (size_t)(bn + dr) * rowstride + 0;
        const float dv = moe::half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint32_t sh = (uint32_t)(blk[2] | (blk[3] << 8));
        const uint8_t* sl = blk + 4;
        __half* dst = bufs[0] + dr * LDS + ds * 64;
        #pragma unroll
        for (int ib = 0; ib < 2; ib++) {
            const int ibg = ds * 2 + ib;        // sub-block 0..7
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
    __syncthreads();

    for (int kt = 0; kt < nkt; kt++) {
        __half* cur = bufs[kt & 1];
        // ---- mma over the decoded tile (B from smem; A from gmem, L2-hot).
        // Issues to the tensor-core pipe; the dequant below runs on the ALU
        // pipe while the TC chews -> overlap instead of serialization.
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[1];
            const __half* arow = A + (size_t)(bm + wm) * K + kt * BK + kk;
            wmma::load_matrix_sync(af[0], arow, K);
            wmma::load_matrix_sync(af[1], arow + 16 * K, K);
            wmma::load_matrix_sync(bf[0], &cur[wn * LDS + kk], LDS);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
        }
        // ---- dequant tile kt+1 into the other buffer (disjoint smem region;
        // overwrites the buffer mma(kt-1) read, which every warp passed already)
        if (kt + 1 < nkt) {
            __half* nxt = bufs[(kt + 1) & 1];
            const uint8_t* blk = W + (size_t)(bn + dr) * rowstride + (size_t)(kt + 1) * 136;
            const float dv = moe::half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint32_t sh = (uint32_t)(blk[2] | (blk[3] << 8));
            const uint8_t* sl = blk + 4;
            __half* dst = nxt + dr * LDS + ds * 64;
            #pragma unroll
            for (int ib = 0; ib < 2; ib++) {
                const int ibg = ds * 2 + ib;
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
        __syncthreads();
    }

    float* Cr = C + (size_t)z * M * N;
    #pragma unroll
    for (int i = 0; i < 2; i++)
        wmma::store_matrix_sync(Cr + (size_t)(bm + wm + i * 16) * N + bn + wn,
                                acc[i][0], N, wmma::mem_row_major);
}

int main(int argc, char** argv) {
    const int reps = (argc > 1) ? atoi(argv[1]) : 128;
    const std::string wdir = (argc > 2) ? argv[2] : "weights";
    const int M = 64, N = 512, K = 2048;
    const int rowstride = (K / 256) * 136;       // 1088 B per expert row

    printf("iq4_gemm_pipe: M=%d N=%d K=%d reps=%d (grid %d x 1 x %d), smem %d B\n",
           M, N, K, reps, N / BN, reps, SMEM_BYTES);

    // real expert-0 gate weights (first N rows)
    std::vector<uint8_t> W((size_t)N * rowstride);
    {
        const std::string p = wdir + "/blk_0_ffn_gate_exps_weight.bin";
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); return 1; }
        const size_t got = fread(W.data(), 1, W.size(), f);
        fclose(f);
        if (got != W.size()) { fprintf(stderr, "short read %s: %zu\n", p.c_str(), got); return 1; }
    }

    // synthetic activations, identical distribution/seed to iq4_gemm.cu
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> fA((size_t)M * K);
    for (auto& v : fA) v = nd(rng);
    std::vector<__half> hA((size_t)M * K);
    for (size_t i = 0; i < fA.size(); i++) { hA[i] = __float2half(fA[i]); fA[i] = __half2float(hA[i]); }

    __half *dA = nullptr; uint8_t *dW = nullptr; float *dC = nullptr;
    CU(cudaMalloc(&dA, fA.size() * sizeof(__half)));
    CU(cudaMalloc(&dW, W.size()));
    CU(cudaMalloc(&dC, (size_t)reps * M * N * sizeof(float)));
    CU(cudaMemcpy(dA, hA.data(), fA.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));

    dim3 grid(N / BN, M / BM, 1);
    // ---- correctness: replica 0 vs host reference (exact fp32 dequant, double accum)
    iq4_gemm_pipe<<<grid, 128, SMEM_BYTES>>>(dA, dW, dC, M, N, K, rowstride);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    std::vector<float> dC0((size_t)M * N);
    CU(cudaMemcpy(dC0.data(), dC, dC0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> wq(K);                    // exact dequant of one row
    double num = 0, den = 0, ma = 0;
    for (int n = 0; n < N; n++) {
        moe::dequant_iq4xs(W.data() + (size_t)n * rowstride, wq.data(), K / 256);
        for (int m = 0; m < M; m++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)fA[(size_t)m * K + k] * wq[k];
            const double d = s - dC0[(size_t)m * N + n];
            num += d * d; den += s * s; if (fabs(d) > ma) ma = fabs(d);
        }
    }
    const double rel = sqrt(num / den);
    printf("correctness: rel-L2=%.3e maxabs=%.3e -> %s (gate 2e-3; expected ~2-3e-4 from fp16 W rounding)\n",
           rel, ma, rel < 2e-3 ? "PASS" : "FAIL");
    if (rel >= 2e-3) return 1;

    // ---- timing: median of 10 launches, same accounting as tc_probe / iq4_gemm
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
    dim3 gfull(N / BN, M / BM, reps);
    std::vector<float> ms;
    for (int i = 0; i < 10; i++) {
        CU(cudaEventRecord(e0));
        iq4_gemm_pipe<<<gfull, 128, SMEM_BYTES>>>(dA, dW, dC, M, N, K, rowstride);
        CU(cudaEventRecord(e1));
        CU(cudaEventSynchronize(e1));
        float f = 0; CU(cudaEventElapsedTime(&f, e0, e1));
        ms.push_back(f);
    }
    std::sort(ms.begin(), ms.end());
    const double t = ms[ms.size() / 2];
    const double flops = (double)reps * 2.0 * M * N * K;
    const double tflops = flops / (t * 1e-3) / 1e12;
    printf("median %.3f ms -> %.1f TFLOP/s  (%.0f%% of fp16-TC peak 165.2, %.0f%% of tc_probe 125)\n",
           t, tflops, 100.0 * tflops / 165.2, 100.0 * tflops / 125.0);
    printf("min %.3f ms\n", ms[0]);
    return 0;
}