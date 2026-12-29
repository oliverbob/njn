#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace njn {

constexpr int MAX_SPEC_K = 12;        // 1 bonus token + up to 11 draft tokens
constexpr int MAX_EXPERTS = 256;      // Qwen4-35B-A3B expert pool (256 experts, top-8)
constexpr int TOP_K_EXPERTS = 8;      // Active experts per token

// 128-byte aligned cache-line control block shared between host (mapped) & GPU
struct alignas(128) DeviceDecodeState {
    // Inputs populated by Stage A (host suffix) or previous step's rejection sampler
    int32_t input_tokens[MAX_SPEC_K];     // [0] = verified token, [1..K-1] = draft tokens
    int32_t position_ids[MAX_SPEC_K];     // Exact RoPE positions for each candidate
    int32_t tree_parent_idx[MAX_SPEC_K];  // Ancestor index in verification block (-1 for root)

    // Dynamic execution control flags
    int32_t active_k;                     // Current verification width (1 .. MAX_SPEC_K)
    int32_t kv_seq_len;                   // Valid committed KV cache length
    int32_t skip_neural_draft;            // 1 = Stage A suffix hit, skip Stage B DFlash2
    int32_t winning_slot;                 // Selected GDN/conv state slot (0 .. active_k-1)

    // Outputs read asynchronously by host streaming loop
    int32_t accepted_tokens[MAX_SPEC_K];
    int32_t accepted_count;               // 1 .. active_k
    uint32_t step_counter;
    uint64_t rng_seed;                    // Philox counter for stochastic rejection sampling
};

} // namespace njn
