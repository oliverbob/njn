// dequant.hpp - GPU/CPU decoders for the quant types used by Qwen4-35B-A3B layer-0 MoE.
//
// Quant formats and block layouts are taken from ggml (MIT, (c) ggml-org):
//   - IQ4_XS  (block_iq4_xs,  QK_K=256, 136 B/block)  ggml/src/ggml-quants.c dequantize_row_iq4_xs
//   - Q4_K    (block_q4_K,    QK_K=256, 144 B/block)  ggml/src/ggml-quants.c dequantize_row_q4_K
//   - Q8_0    (block_q8_0,    QK_K=32,   34 B/block)  ggml/src/ggml-quants.c dequantize_row_q8_0
// The kvalues_iq4nl grid is from ggml/src/ggml-common.h.
//
// These functions decode a contiguous run of blocks into f32. They are layout
// agnostic: the caller decides which bytes form a row. Verified against ggml's
// own dequantize_row_* (ground truth) in test_dequant.cpp.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>

#ifndef MOE_DEVICE
#define MOE_HOST __host__
#define MOE_DEV  __device__
#else
#define MOE_HOST __host__ __device__
#define MOE_DEV  __device__
#endif

namespace moe {

// ---- fp16 (IEEE half) -> fp32 ----------------------------------------------
// Bit-identical port of ggml's ggml_compute_fp16_to_fp32 (ggml/src/ggml-impl.h,
// MIT (c) ggml-org): magic-number normalization for normals, magic subtraction
// for subnormals. Handles all 65536 inputs exactly (verified vs ggml).
MOE_HOST MOE_DEV inline float fp32_from_bits(uint32_t x) { float f; memcpy(&f, &x, 4); return f; }
MOE_HOST MOE_DEV inline uint32_t fp32_to_bits(float f) { uint32_t x; memcpy(&x, &f, 4); return x; }

MOE_HOST MOE_DEV inline float half_to_float(uint16_t h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}

// IQ4_XS 16-value grid (ggml kvalues_iq4nl). Split definition: nvcc does not
// expose namespace-scope constexpr arrays to device code, and a plain
// __device__ variable is invisible to host code.
#ifdef __CUDA_ARCH__
__device__ const int8_t kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
#else
constexpr int8_t kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
#endif

// ---- IQ4_XS ------------------------------------------------------------------
// One 256-element block = 136 bytes:
//   [0:2]   d      (fp16 super-block scale)
//   [2:4]   scales_h (uint16, 2 bits per 32-subblock)
//   [4:8]   scales_l (4 bytes, 4 bits per 32-subblock)
//   [8:136] qs     (128 bytes = 256 4-bit codes)
// Decodes `nblocks` blocks into out[256*nblocks].
MOE_HOST MOE_DEV inline void dequant_iq4xs(const uint8_t* __restrict__ src,
                                           float* __restrict__ out, int nblocks) {
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b = src + (size_t)i * 136;
        float d = half_to_float((uint16_t)(b[0] | (b[1] << 8)));
        uint32_t scales_h = (uint32_t)(b[2] | (b[3] << 8));
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8;
        float* y = out + (size_t)i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) | ((scales_h >> (2 * ib)) & 3) << 4;
            float dl = d * (float)(ls - 32);
            const uint8_t* q = qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * (float)kIQ4NL[q[j] & 0xf];
                y[j + 16] = dl * (float)kIQ4NL[q[j] >> 4];
            }
            y += 32;
        }
    }
}

// ---- Q4_K --------------------------------------------------------------------
// One 256-element block = 144 bytes:
//   [0:2] d (fp16), [2:4] dmin (fp16), [4:16] scales (12 B), [16:144] qs (128 B)
MOE_HOST MOE_DEV inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j    ] >> 6) << 4);
    }
}

MOE_HOST MOE_DEV inline void dequant_q4_K(const uint8_t* __restrict__ src,
                                          float* __restrict__ out, int nblocks) {
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b = src + (size_t)i * 144;
        float d   = half_to_float((uint16_t)(b[0] | (b[1] << 8)));
        float min = half_to_float((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t* scales = b + 4;
        const uint8_t* q = b + 16;
        float* y = out + (size_t)i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, sc, m);
            float d1 = d * (float)sc, m1 = min * (float)m;
            get_scale_min_k4(is + 1, scales, sc, m);
            float d2 = d * (float)sc, m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) y[l]      = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (float)(q[l] >> 4)  - m2;
            q += 32; is += 2; y += 64;
        }
    }
}

// ---- Q8_0 -------------------------------------------------------------------
// One 32-element block = 34 bytes: [0:2] d (fp16), [2:34] qs (32 x int8)
MOE_HOST MOE_DEV inline void dequant_q8_0(const uint8_t* __restrict__ src,
                                          float* __restrict__ out, int nblocks) {
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b = src + (size_t)i * 34;
        float d = half_to_float((uint16_t)(b[0] | (b[1] << 8)));
        const int8_t* q = (const int8_t*)(b + 2);
        float* y = out + (size_t)i * 32;
        for (int j = 0; j < 32; ++j) y[j] = d * (float)q[j];
    }
}

} // namespace moe
