// test_moe_w3a16.cu — first standalone W3A16 MoE kernel: correctness oracle +
// bandwidth harness.
//
// This is the BASELINE shape (thread-per-output-column, m accumulators):
// correct-by-construction, NOT the performance shape (row-per-thread access is
// uncoalesced across threads). Its job: (1) prove the 3-bit unpack + scale math
// against a CPU reference, (2) establish the GB/s floor the repacked, warp-
// parallel kernel (seppia gemm_iq4xs shape per PORT_PLAN "First-port read")
// must beat.
//
// Runs in a few MB of VRAM — safe alongside other GPU tenants (test, not the
// decode loop: plain cudaMalloc is fine here; the static-arena rule applies to
// engine runtime, not tests).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "kernels/moe_batch_w3a16.cuh"

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                          \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// Test dims: K padded to 2050 (205 words of 10) so packing is exact; real
// hidden is 2048 — the 2-word pad is harmless for a correctness/bw baseline.
constexpr int K_DIM  = 2050;
constexpr int N_DIM  = 1024;              // gate+up rows (2 * 512 inter)
constexpr int WORDS  = K_DIM / 10;       // 205 uint32 per row
constexpr int SCALES = (K_DIM + 34) / 35; // 59 group scales per row (35 elems)
constexpr int M_TOK  = njn::MAX_SPEC_K;   // 12 verification candidates

// Baseline kernel: one thread per output column; streams that column's packed
// row once and applies it to all M candidates (weight amortization across K).
__global__ void moe_w3a16_baseline_kernel(
    const uint32_t* __restrict__ packed,   // [N_DIM, WORDS]
    const half* __restrict__ scales,       // [N_DIM, SCALES]
    const half* __restrict__ x,            // [M_TOK, K_DIM]
    half* __restrict__ out,                // [M_TOK, N_DIM]
    int m)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N_DIM) return;

    float acc[M_TOK];
    #pragma unroll
    for (int i = 0; i < M_TOK; ++i) acc[i] = 0.0f;

    const uint32_t* row = packed + (size_t)n * WORDS;
    const half* srow = scales + (size_t)n * SCALES;

    for (int w = 0; w < WORDS; ++w) {
        // Group scale for this word's first element (35-elem groups; a word
        // spans at most 2 groups — use the group of its first element for the
        // baseline; exactness is verified against the CPU ref which does the
        // same simple grouping... no: CPU ref uses per-element group. Keep
        // kernel per-element too, cheap enough at this size.)
        const uint32_t word = row[w];
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            const int k = w * 10 + j;
            if (k >= K_DIM) break;
            const int sg = k / 35;
            const float s = __half2float(srow[sg]);
            const float v = (float)((int)((word >> (j * 3)) & 0x7u) - 4) * s;
            #pragma unroll
            for (int i = 0; i < M_TOK; ++i) {
                if (i < m) acc[i] += v * __half2float(x[i * K_DIM + k]);
            }
        }
    }

    for (int i = 0; i < m; ++i) out[i * N_DIM + n] = __float2half(acc[i]);
}

// Deterministic LCG so runs are reproducible.
static inline uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }

int main(int argc, char** argv) {
    const int m = (argc > 1) ? std::min(argc - 1, M_TOK) : M_TOK;

    std::vector<uint32_t> h_packed((size_t)N_DIM * WORDS, 0);
    std::vector<half> h_scales((size_t)N_DIM * SCALES);
    std::vector<half> h_x((size_t)M_TOK * K_DIM);
    std::vector<half> h_out((size_t)M_TOK * N_DIM);

    uint32_t seed = 3407;
    for (auto& v : h_packed) v = lcg(seed);
    for (auto& v : h_scales) {
        float s = 0.01f + 0.005f * float(lcg(seed) & 0xffff) / 65535.0f;
        v = __float2half(s);
    }
    for (auto& v : h_x) {
        float u = float(lcg(seed) & 0xffff) / 65535.0f;
        v = __float2half((u - 0.5f) * 0.4f);
    }

    // CPU reference (fp32 dequant + dot, same grouping as the kernel).
    std::vector<float> ref((size_t)m * N_DIM, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int n = 0; n < N_DIM; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K_DIM; ++k) {
                const uint32_t word = h_packed[(size_t)n * WORDS + k / 10];
                const int code = (int)((word >> ((k % 10) * 3)) & 0x7u) - 4;
                const float s = __half2float(h_scales[(size_t)n * SCALES + k / 35]);
                acc += code * s * __half2float(h_x[(size_t)i * K_DIM + k]);
            }
            ref[(size_t)i * N_DIM + n] = acc;
        }
    }

    uint32_t* d_packed = nullptr; half* d_scales = nullptr;
    half *d_x = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_packed, h_packed.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    const int threads = 128;
    const int blocks = (N_DIM + threads - 1) / threads;
    dim3 grid(blocks);

    // Warmup + correctness.
    moe_w3a16_baseline_kernel<<<grid, threads>>>(d_packed, d_scales, d_x, d_out, m);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_out_res((size_t)m * N_DIM);
    CUDA_CHECK(cudaMemcpy(h_out_res.data(), d_out, h_out_res.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < m; ++i)
        for (int n = 0; n < N_DIM; ++n) {
            double e = std::fabs(double(__half2float(h_out_res[i * N_DIM + n])) - ref[i * N_DIM + n]);
            max_err = std::fmax(max_err, e);
        }
    const double tol = 2e-2;
    const bool ok = max_err < tol;
    std::printf("correctness m=%d: max|gpu-cpu| = %.3e (tol %.0e) -> %s\n",
                m, max_err, tol, ok ? "PASS" : "FAIL");

    // Bandwidth: 100 timed iterations. Logical bytes = weights (read once per
    // step, amortized across m) + activations + output.
    const int ITERS = 100;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int it = 0; it < ITERS; ++it)
        moe_w3a16_baseline_kernel<<<grid, threads>>>(d_packed, d_scales, d_x, d_out, m);
    cudaEventRecord(t1);
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
    const double us = double(ms) * 1000.0 / ITERS;
    const double wbytes = double(N_DIM) * WORDS * 4 + double(N_DIM) * SCALES * 2;
    const double abytes = double(m) * K_DIM * 2 + double(m) * N_DIM * 2;
    const double gbs = (wbytes + abytes) / (us * 1e-6) / 1e9;
    std::printf("perf m=%d: %.1f us/step, logical %.1f MB/step, achieved %.1f GB/s "
                "(roofline 959.6 GB/s = %.1f%%)\n",
                m, us, (wbytes + abytes) / 1e6, gbs, 100.0 * gbs / 959.6);
    std::printf("weights-per-token amortization: %.2f MB/token at m=%d "
                "(M=1 would be %.2f MB/token)\n",
                wbytes / m / 1e6, m, wbytes / 1e6);

    cudaFree(d_packed); cudaFree(d_scales); cudaFree(d_x); cudaFree(d_out);
    return ok ? 0 : 1;
}
