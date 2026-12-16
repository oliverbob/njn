#define __host__
#define __device__
#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include "dequant.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

int main() {
    ggml_cpu_init();
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0, 1);

    // 1. fp16 conversion, all finite inputs
    int bad = 0, sub = 0;
    for (int h = 0; h < 65536; ++h) {
        float a = moe::half_to_float(h), b = ggml_fp16_to_fp32((ggml_fp16_t)h);
        if (std::isnan(b)) continue;
        if (a != b) { bad++; if (((h >> 10) & 31) == 0) sub++;
            if (bad == 1) printf("first fp16 mismatch h=0x%04x ours=%g ggml=%g\n", h, a, b); }
    }
    printf("fp16: %d mismatches (%d subnormal)\n", bad, sub);

    // 2. decoders vs ggml dequantize, on ggml-quantized random data
    const int K = 2048, R = 512;
    std::vector<float> w((size_t)K * R);
    for (auto & v : w) v = 0.02f * nd(rng);
    struct { ggml_type t; void (*f)(const uint8_t*, float*, int); int qk; } cases[] = {
        { GGML_TYPE_IQ4_XS, moe::dequant_iq4xs, 256 },
        { GGML_TYPE_Q4_K,   moe::dequant_q4_K,  256 },
        { GGML_TYPE_Q8_0,   moe::dequant_q8_0,   32 } };
    std::vector<uint8_t> iq; std::vector<float> iqf(w.size());
    for (auto & c : cases) {
        std::vector<uint8_t> q(ggml_row_size(c.t, K) * R);
        ggml_quantize_chunk(c.t, w.data(), q.data(), 0, R, K, nullptr);
        std::vector<float> a(w.size()), b(w.size());
        c.f(q.data(), a.data(), w.size() / c.qk);
        ggml_get_type_traits(c.t)->to_float(q.data(), b.data(), w.size());
        double mx = 0; for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, (double)std::fabs(a[i] - b[i]));
        printf("%-7s max abs diff vs ggml: %g\n", ggml_type_name(c.t), mx);
        if (c.t == GGML_TYPE_IQ4_XS) { iq = q; iqf = b; }
    }

    // 3. what does ggml's quantized mul_mat actually compute?
    const int T = 4;
    std::vector<float> x(K * T);
    for (auto & v : x) v = nd(rng);
    ggml_context * ctx = ggml_init({ 256u << 20, nullptr, false });
    ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, K, R);
    ggml_tensor * B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    memcpy(A->data, iq.data(), iq.size());
    memcpy(B->data, x.data(), x.size() * 4);
    ggml_tensor * C = ggml_mul_mat(ctx, A, B);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, C);
    ggml_graph_compute_with_ctx(ctx, g, 2);

    // activations rounded to int8, one scale per 256 values (Q8_K)
    std::vector<block_q8_K> qx(K / 256 * T);
    for (int t = 0; t < T; ++t) quantize_row_q8_K_ref(&x[(size_t)t * K], &qx[(size_t)t * K / 256], K);

    double n = 0, e32 = 0, e8 = 0;
    for (int t = 0; t < T; ++t) for (int r = 0; r < R; ++r) {
        double f = 0, q = 0;
        for (int i = 0; i < K; ++i) {
            const block_q8_K & bl = qx[t * K / 256 + i / 256];
            f += (double)iqf[(size_t)r * K + i] * x[(size_t)t * K + i];
            q += (double)iqf[(size_t)r * K + i] * (bl.qs[i % 256] * bl.d);
        }
        double ref = ((float*)C->data)[t * R + r];
        n += ref * ref; e32 += (ref - f) * (ref - f); e8 += (ref - q) * (ref - q);
    }
    printf("ggml mul_mat vs f32 activations : rel err %.3e\n", sqrt(e32 / n));
    printf("ggml mul_mat vs int8 activations: rel err %.3e\n", sqrt(e8 / n));
}
