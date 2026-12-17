// cpu_quant.hpp — CPU mirrors of the GPU quantization/dequantization used by
// seppia_q8_gemv.cuh, shared by the correctness test and the bench.
// Compiled by nvcc (host code; __half math is available on the host).

#pragma once

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace njn_dense_cpu {

// Symmetric q8 weight row: per 32-col block, d = amax/127 stored fp16,
// q = clamp(round(w / (float)d), -127, 127). Mirrors the seppia repack the
// GPU kernel consumes (wd is fp16 exactly as the kernel reads it).
struct QuantWeights {
    std::vector<int8_t> q;   // rows * cols
    std::vector<__half> d;   // rows * (cols/32)
};

inline QuantWeights quant_weights_f32_q8(const float* w, int rows, int cols) {
    QuantWeights out;
    out.q.assign(static_cast<size_t>(rows) * cols, 0);
    out.d.assign(static_cast<size_t>(rows) * (cols / 32), __half(0.0f));
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + static_cast<size_t>(r) * cols;
        int8_t* qr = out.q.data() + static_cast<size_t>(r) * cols;
        __half* dr = out.d.data() + static_cast<size_t>(r) * (cols / 32);
        for (int b = 0; b < cols / 32; ++b) {
            const float* blk = wr + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
            const float d32 = amax * (1.0f / 127.0f);
            const __half d16 = __float2half_rn(d32);
            const float dinv = (amax > 0.0f) ? 1.0f / __half2float(d16) : 0.0f;
            dr[b] = d16;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(lrintf(blk[i] * dinv));
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                qr[b * 32 + i] = static_cast<int8_t>(q);
            }
        }
    }
    return out;
}

// Dequantize q8_1 prologue output (qs: nblocks*8 int32 words, ds: nblocks
// float2 with d in .x) back to fp32. Word w of a block holds activations
// 4w..4w+3 in little-endian bytes.
inline void dequant_x_q8_1(const int32_t* qs, const float2* ds, int nblocks, float* out) {
    for (int b = 0; b < nblocks; ++b) {
        const float d = ds[b].x;
        for (int w = 0; w < 8; ++w) {
            const uint32_t word = static_cast<uint32_t>(qs[b * 8 + w]);
            for (int i = 0; i < 4; ++i) {
                const int32_t q = static_cast<int32_t>(static_cast<int8_t>((word >> (8 * i)) & 0xFFu));
                out[b * 32 + w * 4 + i] = d * static_cast<float>(q);
            }
        }
    }
}

// CPU mirror of the GPU prologue (quantize_x_q8_1_flat_kernel): bf16 values
// arrive as float here; produces the same q8_1 scratch layout.
inline void quant_x_cpu(const float* x, int m, int cols, std::vector<int32_t>& qs,
                        std::vector<float2>& ds) {
    const int nblocks = cols / 32;
    qs.assign(static_cast<size_t>(m) * nblocks * 8, 0);
    ds.assign(static_cast<size_t>(m) * nblocks, float2{0.0f, 0.0f});
    for (int row = 0; row < m; ++row) {
        for (int b = 0; b < nblocks; ++b) {
            const float* blk = x + static_cast<size_t>(row) * cols + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
            const float d = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(lrintf(blk[i] * inv));
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                // word i/4, byte i%4 — same packing as the warp shfl version
                uint32_t& word = reinterpret_cast<uint32_t*>(qs.data())[
                    (static_cast<size_t>(row) * nblocks + b) * 8 + (i >> 2)];
                word |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * (i & 3));
            }
            ds[static_cast<size_t>(row) * nblocks + b] = float2{d, 0.0f};
        }
    }
}

inline double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = a[i], db = b[i];
        num += (da - db) * (da - db);
        den += db * db;
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace njn_dense_cpu