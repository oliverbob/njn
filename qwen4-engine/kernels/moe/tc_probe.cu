// tc_probe.cu - Milestone 1 of the Tensor-Core plan (see KERNEL.md
// "Tensor-Core plan"): standalone fp16 wmma GEMM throughput probe for the
// expert gate/up shape:  C[64,512] = A[64,2048] x W^T,  W[512,2048] stored
// n-major (exactly the IQ4_XS expert-row layout, but pre-dequantized to fp16
// here). No IQ4 decoding in this milestone - it measures the mma.sync ceiling
// for these shapes vs the scalar kernel's ~2.3 TFLOP/s (test_moe bench,
// T=2048 whole-layer).
//
// Design: BM=64 BN=64 BK=32, 128 threads (4 warps, 2x2, 32x32 warp tiles),
// register-prefetch double-buffered smem (gmem loads for tile k+1 issue
// before tile k's mma work; barrier at loop end makes the buffer free),
// grid.z = replicas so 1024 blocks fill the 128 SMs.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_89 tc_probe.cu -o tc_probe
// Run:   ./tc_probe [replicas]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#define CU(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, #e, \
            cudaGetErrorString(_e)); exit(1); } } while (0)

using namespace nvcuda;

static const int M = 64, N = 512, K = 2048;
static const int BM = 64, BN = 64, BK = 32, PAD = 8;
static const int LDS = BK + PAD;   // smem row stride in halves

__global__ void gemm_probe(const half* __restrict__ A, const half* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
    // grid: (N/BN, M/BM, replicas); block: 128 threads = 4 warps (2x2, 32x32 each)
    const int bn   = blockIdx.x * BN;
    const int bm   = blockIdx.y * BM;
    const int z    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (warp >> 1) * 32;   // warp row offset in tile
    const int wn   = (warp & 1) * 32;    // warp col offset in tile

    __shared__ half As[2][BM][LDS];
    __shared__ half Bs[2][BN][LDS];      // n-major: element (k,n) at Bs[n][k]

    const int ntiles = K / BK;

    // gmem -> registers: 2 int4 (8 halves each) per thread per operand.
    // linear int4 index l in [0,256): row = l/4, k-chunk = (l%4)*8.
    int4 ar[2], br[2], ar2[2], br2[2];

    auto ldg = [&](int kt, int4* a, int4* b) {
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int l = c * 128 + tid;
            const int r = l >> 2, k = (l & 3) * 8;
            a[c] = *reinterpret_cast<const int4*>(A + (size_t)(bm + r) * K + kt * BK + k);
            b[c] = *reinterpret_cast<const int4*>(B + (size_t)(bn + r) * K + kt * BK + k);
        }
    };
    auto sts = [&](int buf, const int4* a, const int4* b) {
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int l = c * 128 + tid;
            const int r = l >> 2, k = (l & 3) * 8;
            *reinterpret_cast<int4*>(&As[buf][r][k]) = a[c];
            *reinterpret_cast<int4*>(&Bs[buf][r][k]) = b[c];
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    ldg(0, ar, br);
    sts(0, ar, br);
    __syncthreads();

    for (int kt = 0; kt < ntiles; kt++) {
        const int buf = kt & 1;
        const int nxt = kt + 1;
        if (nxt < ntiles) ldg(nxt, ar2, br2);      // in flight during compute
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf[2];
            wmma::load_matrix_sync(af[0], &As[buf][wm + 0][kk], LDS);
            wmma::load_matrix_sync(af[1], &As[buf][wm + 16][kk], LDS);
            wmma::load_matrix_sync(bf[0], &Bs[buf][wn + 0][kk], LDS);
            wmma::load_matrix_sync(bf[1], &Bs[buf][wn + 16][kk], LDS);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
            wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
        }
        if (nxt < ntiles) sts(buf ^ 1, ar2, br2);  // buffer freed by end-of-loop barrier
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
    printf("tc_probe: M=%d N=%d K=%d reps=%d (grid %d x %d x %d = %d blocks)\n",
           M, N, K, reps, N / BN, M / BM, reps, (N / BN) * (M / BM) * reps);

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<half> hA((size_t)M * K), hB((size_t)N * K);
    std::vector<float> fA((size_t)M * K), fB((size_t)N * K);
    for (auto& v : fA) v = nd(rng);
    for (auto& v : fB) v = nd(rng);
    // round to fp16 and keep the rounded values: the reference must consume
    // exactly what the device consumes, else input rounding (~5e-4 rel)
    // dominates and the 1e-4 gate measures nothing but fp16 quantization.
    for (size_t i = 0; i < hA.size(); i++) { hA[i] = __float2half(fA[i]); fA[i] = __half2float(hA[i]); }
    for (size_t i = 0; i < hB.size(); i++) { hB[i] = __float2half(fB[i]); fB[i] = __half2float(hB[i]); }

    half *dA, *dB; float *dC;
    CU(cudaMalloc(&dA, hA.size() * sizeof(half)));
    CU(cudaMalloc(&dB, hB.size() * sizeof(half)));
    CU(cudaMalloc(&dC, (size_t)reps * M * N * sizeof(float)));
    CU(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));

    dim3 grid(N / BN, M / BM, reps);
    gemm_probe<<<grid, 128>>>(dA, dB, dC, M, N, K);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());

    // correctness: replica 0 vs host fp32 reference
    std::vector<float> dC0((size_t)M * N);
    CU(cudaMemcpy(dC0.data(), dC, dC0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double num = 0, den = 0, ma = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)fA[(size_t)m * K + k] * fB[(size_t)n * K + k];
            double d = s - dC0[(size_t)m * N + n];
            num += d * d; den += s * s; if (fabs(d) > ma) ma = fabs(d);
        }
    double rel = sqrt(num / den);
    printf("correctness: rel-L2=%.3e maxabs=%.3e -> %s\n", rel, ma, rel < 1e-4 ? "PASS" : "FAIL");
    if (rel >= 1e-4) return 1;

    // timing: median of 10 launches
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int i = 0; i < 10; i++) {
        CU(cudaEventRecord(e0));
        gemm_probe<<<grid, 128>>>(dA, dB, dC, M, N, K);
        CU(cudaEventRecord(e1));
        CU(cudaEventSynchronize(e1));
        float f = 0; CU(cudaEventElapsedTime(&f, e0, e1));
        ms.push_back(f);
    }
    std::sort(ms.begin(), ms.end());
    const double t = ms[ms.size() / 2];
    const double flops = (double)reps * 2.0 * M * N * K;
    const double tflops = flops / (t * 1e-3) / 1e12;
    printf("median %.3f ms over %d reps -> %.1f TFLOP/s  (%.0f%% of 4090 fp16-TC peak 165.2)\n",
           t, reps, tflops, 100.0 * tflops / 165.2);
    printf("min %.3f ms\n", ms[0]);
    return 0;
}
