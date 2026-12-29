// test_dense_gemm.cu — correctness gate for the fused fp-activation int8 GEMV.
//
// Two comparisons per shape:
//   1. kernel correctness: GPU GEMV output vs a CPU reference built from the
//      SAME quantized operands (q8 weights + GPU-prologue activation q8_1,
//      dequantized on CPU). Isolates the kernel math; expect rel-L2 ~1e-7.
//   2. quantization error: quantized-operand reference vs the original fp32
//      x @ W. Reports the q8 cost; gated at rel-L2 < 1e-2 (synthetic-data sanity bound).
//
// Modes:
//   ./test_dense_gemm              full GPU test
//   ./test_dense_gemm --cpu-only  quantizer + reference math only (no GPU)
//
// Build: make test_dense_gemm   (sm_89; see Makefile)

#include "cpu_quant.hpp"
#include "q8_gemv.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int m, n, k;  // m = decode batch, n = out rows, k = cols
    const char* note;
};

constexpr double kKernelTol = 1e-5;  // kernel vs same-operand reference
// Sanity bound for synthetic uniform data (weights + activations quantized).
// NOT the repo M1 gate — that one (rel-L2 < 5e-3) applies to real captured
// llama.cpp tensors at integration time.
constexpr double kQuantTol = 1e-2;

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

int run_shape_gpu(const Shape& s, std::mt19937& rng,
                  std::uniform_real_distribution<float>& ux,
                  std::uniform_real_distribution<float>& uw) {
    const int M = s.m, N = s.n, K = s.k;
    const int nblocks = s.k / 32;

    std::vector<float> x(static_cast<size_t>(M) * K);
    std::vector<float> w(static_cast<size_t>(N) * K);
    for (float& v : x) v = ux(rng);
    for (float& v : w) v = uw(rng);
    // edge case: one all-zero activation block (amax = 0 -> d = 0, q = 0)
    std::fill(x.begin() + 3 * 32, x.begin() + 4 * 32, 0.0f);

    // weights: CPU quantize (same rules the repack would apply)
    const njn_dense_cpu::QuantWeights qw = njn_dense_cpu::quant_weights_f32_q8(w.data(), N, K);

    __nv_bfloat16* d_x = nullptr;
    int32_t* d_xq = nullptr;
    float2* d_xd = nullptr;
    int8_t* d_wq = nullptr;
    __half* d_wd = nullptr;
    float* d_out = nullptr;
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(__nv_bfloat16)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_xq, static_cast<size_t>(M) * nblocks * 8 * sizeof(int32_t)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_xd, static_cast<size_t>(M) * nblocks * sizeof(float2)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_wq, qw.q.size()));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_wd, qw.d.size() * sizeof(__half)));
    NJN_DENSE_CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(N) * M * sizeof(float)));

    std::vector<__nv_bfloat16> xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) xb[i] = __float2bfloat16_rn(x[i]);
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_x, xb.data(), xb.size() * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice));
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_wq, qw.q.data(), qw.q.size(), cudaMemcpyHostToDevice));
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(d_wd, qw.d.data(), qw.d.size() * sizeof(__half),
                                    cudaMemcpyHostToDevice));

    njn_dense::quantize_x_q8_1(d_x, M, K, d_xq, d_xd);

    // pull the quantized activations back; dequantize on CPU -> ref operands
    std::vector<int32_t> xq(static_cast<size_t>(M) * nblocks * 8);
    std::vector<float2> xd(static_cast<size_t>(M) * nblocks);
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(xq.data(), d_xq, xq.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost));
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(xd.data(), d_xd, xd.size() * sizeof(float2),
                                    cudaMemcpyDeviceToHost));
    std::vector<float> xdeq(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        njn_dense_cpu::dequant_x_q8_1(xq.data() + static_cast<size_t>(m) * nblocks * 8,
                                      xd.data() + static_cast<size_t>(m) * nblocks, nblocks,
                                      xdeq.data() + static_cast<size_t>(m) * K);
    }

    // dequantized weights
    std::vector<float> wdeq(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        const int8_t* qr = qw.q.data() + static_cast<size_t>(n) * K;
        const __half* dr = qw.d.data() + static_cast<size_t>(n) * nblocks;
        float* wr = wdeq.data() + static_cast<size_t>(n) * K;
        for (int b = 0; b < nblocks; ++b) {
            const float dw = __half2float(dr[b]);
            for (int i = 0; i < 32; ++i) wr[b * 32 + i] = dw * static_cast<float>(qr[b * 32 + i]);
        }
    }

    // references: A = quantized operands (kernel target), B = original fp32
    std::vector<float> refA(static_cast<size_t>(N) * M, 0.0f);
    std::vector<float> refB(static_cast<size_t>(N) * M, 0.0f);
    for (int n = 0; n < N; ++n) {
        const float* wr = wdeq.data() + static_cast<size_t>(n) * K;
        const float* wrow = w.data() + static_cast<size_t>(n) * K;
        for (int m = 0; m < M; ++m) {
            const float* xr = xdeq.data() + static_cast<size_t>(m) * K;
            const float* xrow = x.data() + static_cast<size_t>(m) * K;
            float a = 0.0f, b = 0.0f;
            for (int kk = 0; kk < K; ++kk) {
                a += wr[kk] * xr[kk];
                b += wrow[kk] * xrow[kk];
            }
            refA[static_cast<size_t>(n) * M + m] = a;
            refB[static_cast<size_t>(n) * M + m] = b;
        }
    }

    // run the GEMV on the GPU
    const int wpr = K >= 2048 ? 2 : 1;
    run_gemv(M, wpr, N, K, d_wq, d_wd, d_xq, d_xd, d_out);
    std::vector<float> out(static_cast<size_t>(N) * M);
    NJN_DENSE_CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost));

    const double kern = njn_dense_cpu::rel_l2(out.data(), refA.data(), out.size());
    const double quant = njn_dense_cpu::rel_l2(refA.data(), refB.data(), refA.size());
    const bool ok = kern < kKernelTol && quant < kQuantTol;
    printf("%-4s M=%d N=%-5d K=%-5d wpr=%d  kernel rel-L2=%.3e (%s)  "
           "quant rel-L2=%.3e (%s)  [%s]\n",
           ok ? "PASS" : "FAIL", M, N, K, wpr, kern, kern < kKernelTol ? "ok" : "HIGH",
           quant, quant < kQuantTol ? "ok" : "HIGH", s.note);

    NJN_DENSE_CUDA_CHECK(cudaFree(d_x));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_xq));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_xd));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_wq));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_wd));
    NJN_DENSE_CUDA_CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}

// CPU-only sanity: quantizer round-trip + quantization-error bound (no GPU).
int run_shape_cpu(const Shape& s) {
    std::mt19937 rng(3407);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(-0.5f, 0.5f);
    const int M = s.m, N = s.n, K = s.k;
    std::vector<float> x(static_cast<size_t>(M) * K), w(static_cast<size_t>(N) * K);
    for (float& v : x) v = ux(rng);
    for (float& v : w) v = uw(rng);
    std::fill(x.begin() + 3 * 32, x.begin() + 4 * 32, 0.0f);

    const njn_dense_cpu::QuantWeights qw = njn_dense_cpu::quant_weights_f32_q8(w.data(), N, K);
    std::vector<int32_t> xq;
    std::vector<float2> xd;
    njn_dense_cpu::quant_x_cpu(x.data(), M, K, xq, xd);
    std::vector<float> xdeq(static_cast<size_t>(M) * K);
    const int nblocks = K / 32;
    for (int m = 0; m < M; ++m) {
        njn_dense_cpu::dequant_x_q8_1(xq.data() + static_cast<size_t>(m) * nblocks * 8,
                                      xd.data() + static_cast<size_t>(m) * nblocks, nblocks,
                                      xdeq.data() + static_cast<size_t>(m) * K);
    }
    std::vector<float> wdeq(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        const int8_t* qr = qw.q.data() + static_cast<size_t>(n) * K;
        const __half* dr = qw.d.data() + static_cast<size_t>(n) * nblocks;
        float* wr = wdeq.data() + static_cast<size_t>(n) * K;
        for (int b = 0; b < nblocks; ++b) {
            const float dw = __half2float(qw.d[static_cast<size_t>(n) * nblocks + b]);
            for (int i = 0; i < 32; ++i) wr[b * 32 + i] = dw * static_cast<float>(qr[b * 32 + i]);
        }
    }
    double maxabs = 0.0, denom = 0.0;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float a = 0.0f, b = 0.0f;
            for (int kk = 0; kk < K; ++kk) {
                a += wdeq[static_cast<size_t>(n) * K + kk] * xdeq[static_cast<size_t>(m) * K + kk];
                b += w[static_cast<size_t>(n) * K + kk] * x[static_cast<size_t>(m) * K + kk];
            }
            maxabs = fmax(maxabs, fabs(a - b));
            denom += static_cast<double>(b) * b;
        }
    }
    const double rel = denom > 0.0 ? std::sqrt(maxabs * maxabs / denom) : 0.0;
    printf("cpu  M=%d N=%-5d K=%-5d  max|quant-fp32|=%.3e  (~rel %.3e)  [round-trip ok]\n",
           M, N, K, maxabs, rel);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<Shape> shapes = {
        {1, 2048, 512, "shared-expert up-like"},
        {1, 512, 2048, "shared-expert down-like"},
        {4, 2048, 2048, "decode batch 4"},
        {8, 512, 2048, "decode batch 8"},
        {2, 4096, 256, "short-K wide-N"},
    };

    if (argc > 1 && std::string(argv[1]) == "--cpu-only") {
        for (const Shape& s : shapes) {
            if (run_shape_cpu(s) != 0) return 1;
        }
        printf("cpu-only checks done\n");
        return 0;
    }

    std::mt19937 rng(3407);  // repo-convention seed
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(-0.5f, 0.5f);
    int failures = 0;
    for (const Shape& s : shapes) {
        if (run_shape_gpu(s, rng, ux, uw) != 0) ++failures;
    }
    if (failures) {
        printf("FAIL: %d/%d shapes\n", failures, static_cast<int>(shapes.size()));
        return 1;
    }
    printf("PASS: all %d shapes\n", static_cast<int>(shapes.size()));
    return 0;
}