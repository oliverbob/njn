// bench_dense_gemm.cu — decode-shape bandwidth bench for the ported seppia
// q8 GEMV (seppia_q8_gemv.cuh). Reports per-call us and achieved weight
// bandwidth (GB/s) vs the 4090's ~1008 GB/s theoretical peak.
//
// The measured loop is the GEMV itself; the quantize prologue runs once
// before warmup (in the real decode path it is per-token work that replaces
// the per-matmul quantize kernels — see KERNEL.md).
//
// Weight buffers are ROTATED across iterations through >120 MB of distinct
// weight copies, so the measurement streams from DRAM like real decode does
// (the model is ~20 GB; every token re-reads weights). Without rotation the
// small shapes sit in the 4090's 72 MB L2 and report misleading ">100% peak".
//
// Build: make bench_dense_gemm   (sm_89)
// Run:   ./bench_dense_gemm            default matrix (below)
//        ./bench_dense_gemm N K M      one shape

#include "cpu_quant.hpp"
#include "seppia_q8_gemv.cuh"

#include <cuda_bf16.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kWarmup = 50;
constexpr int kIters = 200;
constexpr double kPeakGBs = 1008.0;  // RTX 4090 theoretical

struct BenchShape {
    int m, n, k;
};

// M and WARPS_PER_ROW are template params; dispatch on the host side.
void run_gemv(int M, int wpr, int rows, int cols, const int8_t* wq, const __half* wd,
              const int32_t* xq, const float2* xd, float* out) {
#define NJN_CASE(mm)                                                       \
    if (M == (mm)) {                                                       \
        if (wpr == 2) {                                                    \
            njn_dense::gemv_q8_dp4a<mm, 2>(rows, cols, wq, wd, xq, xd, out); \
        } else {                                                           \
            njn_dense::gemv_q8_dp4a<mm, 1>(rows, cols, wq, wd, xq, xd, out); \
        }                                                                  \
        return;                                                            \
    }
    NJN_CASE(1)
    NJN_CASE(2)
    NJN_CASE(4)
    NJN_CASE(8)
#undef NJN_CASE
    fprintf(stderr, "unsupported M=%d\n", M);
    std::exit(1);
}

double bench_one(const BenchShape& bs, double* us_out) {
    const int M = bs.m, N = bs.n, K = bs.k;
    const int nblocks = bs.k / 32;
    std::mt19937 rng(3407);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> w(static_cast<size_t>(N) * K);
    for (float& v : w) v = u(rng);
    const njn_dense_cpu::QuantWeights qw = njn_dense_cpu::quant_weights_f32_q8(w.data(), N, K);

    __nv_bfloat16* d_x = nullptr;
    int32_t* d_xq = nullptr;
    float2* d_xd = nullptr;
    float* d_out = nullptr;
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_xq, static_cast<size_t>(M) * nblocks * 8 * sizeof(int32_t)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_xd, static_cast<size_t>(M) * nblocks * sizeof(float2)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(N) * M * sizeof(float)));

    // rotate through >120 MB of weight copies so the measurement streams from
    // DRAM (L2 on the 4090 is 72 MB; real decode never hits it for weights)
    const double weight_bytes =
        static_cast<double>(N) * K + static_cast<double>(N) * (K / 32) * 2.0;
    int nbufs = static_cast<int>(120.0e6 / weight_bytes);
    if (nbufs < 2) nbufs = 2;
    if (nbufs > 512) nbufs = 512;
    std::vector<int8_t*> d_wq(static_cast<size_t>(nbufs), nullptr);
    std::vector<__half*> d_wd(static_cast<size_t>(nbufs), nullptr);
    for (int b = 0; b < nbufs; ++b) {
        NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_wq[b], qw.q.size()));
        NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_wd[b], qw.d.size() * sizeof(__half)));
        NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_wq[b], qw.q.data(), qw.q.size(),
                                        cudaMemcpyHostToDevice));
        NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_wd[b], qw.d.data(), qw.d.size() * sizeof(__half),
                                        cudaMemcpyHostToDevice));
    }

    std::vector<__nv_bfloat16> xb(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = __float2bfloat16_rn(u(rng));
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_x, xb.data(), xb.size() * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice));

    // quantize activations once (prologue not part of the measured GEMV)
    njn_dense::quantize_x_q8_1(d_x, M, K, d_xq, d_xd);

    const int wpr = K >= 2048 ? 2 : 1;
    for (int i = 0; i < kWarmup; ++i) {
        const int b = i % nbufs;
        run_gemv(M, wpr, N, K, d_wq[b], d_wd[b], d_xq, d_xd, d_out);
    }
    NJN_DENSE_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    NJN_DENSE_CUDA_CHECK(cudaEventCreate(&t0));
    NJN_DENSE_CUDA_CHECK(cudaEventCreate(&t1));
    NJN_DENSE_CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < kIters; ++i) {
        const int b = i % nbufs;
        run_gemv(M, wpr, N, K, d_wq[b], d_wd[b], d_xq, d_xd, d_out);
    }
    NJN_DENSE_CUDA_CHECK(cudaEventRecord(t1));
    NJN_DENSE_CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    NJN_DENSE_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    NJN_DENSE_CUDA_CHECK(cudaEventDestroy(t0));
    NJN_DENSE_CUDA_CHECK(cudaEventDestroy(t1));

    NJN_DENSE_CUDA_CHECK(cudaFree(d_x));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_xq));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_xd));
    for (int b = 0; b < nbufs; ++b) {
        NJN_DENSE_CUDA_CHECK(cudaFree(d_wq[b]));
        NJN_DENSE_CUDA_CHECK(cudaFree(d_wd[b]));
    }
    NJN_DENSE_CUDA_CHECK(cudaFree(d_out));

    *us_out = static_cast<double>(ms) * 1000.0 / kIters;
    return weight_bytes / (*us_out * 1e-6) / 1e9;  // GB/s
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<BenchShape> shapes;
    if (argc >= 4) {
        shapes.push_back({std::atoi(argv[3]), std::atoi(argv[1]), std::atoi(argv[2])});
    } else {
        // dense family shapes: shared-expert gate/up + down, plus a square
        const int nk[][2] = {{2048, 512}, {512, 2048}, {2048, 2048}};
        for (const auto& p : nk) {
            for (int m : {1, 2, 4, 8}) shapes.push_back({m, p[0], p[1]});
        }
    }

    printf("%-3s %-6s %-6s %-4s %10s %10s %8s\n", "M", "N", "K", "wpr", "us/call", "GB/s", "%peak");
    for (const BenchShape& bs : shapes) {
        double us = 0.0;
        const double gbs = bench_one(bs, &us);
        const int wpr = bs.k >= 2048 ? 2 : 1;
        printf("%-3d %-6d %-6d %-4d %10.2f %10.1f %7.1f%%\n", bs.m, bs.n, bs.k, wpr, us, gbs,
               100.0 * gbs / kPeakGBs);
    }
    return 0;
}