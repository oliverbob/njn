// iq4_gemm_pipe2.cu - Milestone 2, iteration 3 (see KERNEL.md):
// IQ4_XS weights decoded on-the-fly to fp16 in shared memory, consumed by
// wmma (mma.sync) tensor cores. Same GEMM shape as tc_probe (the fp16
// ceiling probe, 125 TFLOP/s):  C[64,512] = A[64,2048] x W[512,2048]^T,
// but W is REAL expert-0 gate weights (weights/blk_0_ffn_gate_exps_weight.bin,
// row n = 8 IQ4_XS blocks of 136 B at n*1088), decoded per k-tile.
//
// Iteration 3: keeps the naive kernel's BN=64 / 32x32-warp-tile geometry but
// halves the k-tile (BK 256->128) so a DOUBLE-BUFFERED smem fits under 48 KB
// (34,816 B -> 2 CTAs/SM, same as naive). Per k-tile: mma(tile t) issues
// BEFORE dequant(tile t+1) into the other buffer, so tensor-core and ALU work
// overlap; ONE barrier per tile (naive has two). Iteration 2 (pipe, BN=32)
// regressed to 38.2 TF/s because small warp tiles doubled LSU-per-FLOP; this
// isolates the overlap gain at the naive kernel's warp geometry.
//
// RESULT (2026-12-16, same-window A/B): median 0.326 ms -> 52.8 TFLOP/s vs
// naive 49.3 (min 0.325 vs 0.346). Correctness bit-identical to naive
// (rel-L2 2.088e-04, maxabs 2.574e-04). +7%: the overlap works, but the
// naive kernel's 2 CTAs/SM already interleaved dequant/mma across CTAs, so
// the remaining wall to tc_probe's 123-125 is dequant itself (L1 LUT
// traffic + LSU), not serialization. pipe2 supersedes naive as the
// integration baseline for milestone 3; micro-tuning past this has
// diminishing returns - the E2E value is the fused MoE kernel.
//
// Correctness gate: host reference = fp16-rounded A x EXACT fp32 dequant
// (bit-exact moe::dequant_iq4xs) in double; device W is fp16-rounded
// dequant, so expected rel-L2 ~2-3e-4; gate 2e-3 (decode/layout bugs are
// O(1)). The kernel tolerance in KERNEL.md (rel-L2 < 5e-3) is untouched.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_89 iq4_gemm_pipe2.cu -o iq4_gemm_pipe2
// Run:   ./iq4_gemm_pipe2 [replicas] [weights-dir]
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
#define BN 64
#define BK 128              // half an IQ4_XS block per row per k-tile
#define LDS (BK + 8)        // smem row stride (halves); 136, 16B-aligned rows
#define TILE_HALVES (BN * LDS)
#define SMEM_BYTES (2 * TILE_HALVES * (int)sizeof(__half))   // 34,816 B < 48K

// float mirror of moe::kIQ4NL (ggml kvalues_iq4nl) - identical values,
// skips the int8->float conversion per element.
__device__ const float kIQ4NLf[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// Decode k-tile kt = IQ4 block (kt>>1), sub-blocks (kt&1)*4 .. +3, into
// buf[BN][LDS]. dr = tid>>1 (row 0..63), ds = tid&1 handles tile-local
// sub-blocks ds*2, ds*2+1 (64 columns each). Arithmetic identical to the
// naive kernel's dequant phase (same ls/dl products, same RN rounding to
// half, packed two-at-a-time via __float22half2_rn).
__device__ __forceinline__ void deq_tile128(const uint8_t* __restrict__ W,
                                             int bn, int kt, int rowstride,
                                             __half* __restrict__ buf, int tid) {
    const int dr = tid >> 1;                     // row in tile, 0..63
    const int ds = tid & 1;                      // sub-block pair, 0/1
    const uint8_t* blk = W + (size_t)(bn + dr) * rowstride
                             + (size_t)(kt >> 1) * 136;
    const uint8_t* sl = blk + 4;
    const float dv = moe::half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint32_t sh = (uint32_t)(blk[2] | (blk[3] << 8));
    __half* dst = buf + dr * LDS + ds * 64;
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

__global__ void iq4_gemm_pipe2(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                         float* __restrict__ C, int M, int N, int K, int rowstride) {
    // grid (N/BN, M/BM, reps); 128 threads = 4 warps (2x2, 32x32 warp tiles)
    extern __shared__ __half smem[];             // [2][BN][LDS] double-buffered
    __half* bufs[2] = { smem, smem + TILE_HALVES };
    const int bn   = blockIdx.x * BN;
    const int bm   = blockIdx.y * BM;
    const int z    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (warp >> 1) * 32;           // warp row offset in tile
    const int wn   = (warp & 1) * 32;            // warp col offset in tile
    const int nkt  = K / BK;
    // (dequant moved to deq_tile128 - it derives dr/ds from tid itself)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: decode tile 0 into buffer 0
    deq_tile128(W, bn, 0, rowstride, bufs[0], tid);
    __syncthreads();

    for (int kt = 0; kt < nkt; kt++) {
        __half* cur = bufs[kt & 1];
        // ---- mma over the decoded tile; A fragments load straight from gmem (L2-hot)
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
            const __half* arow = A + (size_t)(bm + wm) * K + kt * BK + kk;
            wmma::load_matrix_sync(af[0], arow, K);
            wmma::load_matrix_sync(af[1], arow + 16 * K, K);
            wmma::load_matrix_sync(bf[0], &cur[wn * LDS + kk], LDS);
            wmma::load_matrix_sync(bf[1], &cur[(wn + 16) * LDS + kk], LDS);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
            wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
        }
        // dequant tile kt+1 into the other buffer while the TC pipe chews on
        // tile kt above (disjoint region; it overwrites what mma(kt-1) read,
        // which every warp passed at the previous barrier).
        if (kt + 1 < nkt) deq_tile128(W, bn, kt + 1, rowstride, bufs[(kt + 1) & 1], tid);
        __syncthreads();
    }

    float* Cr = C + (size_t)z * M * N;
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(Cr + (size_t)(bm + wm + i * 16) * N + bn + wn + j * 16,
                                    acc[i][j], N, wmma::mem_row_major);
}

int main(int argc, char** argv) {
    const int reps = (argc > 1) ? atoi(argv[1]) : 128;
    const std::string wdir = (argc > 2) ? argv[2] : "weights";
    const int M = 64, N = 512, K = 2048;
    const int rowstride = (K / 256) * 136;       // 1088 B per expert row

    printf("iq4_gemm_pipe2: M=%d N=%d K=%d reps=%d (grid %d x 1 x %d), smem %d B\n",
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

    // synthetic activations, same distribution as tc_probe; keep fp16-rounded values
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
    iq4_gemm_pipe2<<<grid, 128, SMEM_BYTES>>>(dA, dW, dC, M, N, K, rowstride);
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

    // ---- timing: median of 10 launches, same accounting as tc_probe
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
    dim3 gfull(N / BN, M / BM, reps);
    std::vector<float> ms;
    for (int i = 0; i < 10; i++) {
        CU(cudaEventRecord(e0));
        iq4_gemm_pipe2<<<gfull, 128, SMEM_BYTES>>>(dA, dW, dC, M, N, K, rowstride);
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
