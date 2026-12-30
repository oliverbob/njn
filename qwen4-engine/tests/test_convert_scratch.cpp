// test_convert_scratch.cpp — scheduler-level test for the [TAG_CONVERT_SCRATCH]
// pre-quantized MMVQ consumers (fusion.cu / norm.cu / mmvq.cu / ggml-cuda.cu).
//
// Graph under test (decode-shaped, T=4 tokens):
//
//   x [K,T] f32 --rms_norm--> --mul(scale)--> cur [K,T]
//   y1 = mul_mat(W1_q8_0 [K,N], cur)
//   y2 = mul_mat(W2_q8_0, cur)
//
// The RMS_NORM->MUL producer is registered by ggml_cuda_convert_add_scratch;
// its kernel writes the q8_1 rows once and BOTH matmuls consume them via
// ggml_cuda_convert_lookup instead of quantizing per matmul.
//
// Modes:
//   ./test_convert_scratch            mechanism ON  (shipping default):
//                                     expects counters onsite=0 scratch=2
//   ./test_convert_scratch --onsite   GGML_CUDA_CONVERT_SCRATCH=0:
//                                     expects onsite=2, scratch=0
//
// Both modes also compare the CUDA outputs against a CPU-backend run of the
// same graph (tolerance covers activation q8 quantization, not a bug).
//
// GGML_CUDA_GRAPH_OPT=1 is forced in both modes (the shipping serve default;
// the mechanism used to be disabled under it — that is what this test guards).
//
// Build: see build.sh next to this file. Needs a CUDA device.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int K = 512;   // input features (multiple of 32, < 4*4096)
constexpr int N = 256;   // output features
constexpr int T = 4;     // decode tokens (rows of cur)
constexpr float kEps = 1e-5f;

struct Outputs {
    std::vector<float> y1;
    std::vector<float> y2;
};

// deterministic fillers (no rand dependency; reproducible across modes)
static float frand(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(s >> 8) / 16777216.0f; // [0, 1)
}

// fp32 -> fp16 bits (round toward zero; fine for the test's small positive d)
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0 || exp >= 31) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static std::vector<uint8_t> make_q8_0_weights(int rows_k, int cols_n, uint32_t seed) {
    // block_q8_0 (this fork) = { ggml_half d; int8_t qs[32]; } — 34 bytes per
    // 32-element block (the delta is fp16, not fp32)
    const int nblocks = (rows_k / 32) * cols_n;
    std::vector<uint8_t> buf(static_cast<size_t>(nblocks) * 34, 0);
    uint32_t s = seed;
    for (int b = 0; b < nblocks; ++b) {
        uint8_t * blk = buf.data() + static_cast<size_t>(b) * 34;
        const uint16_t d = f32_to_f16(0.02f + 0.02f * frand(s));
        std::memcpy(blk, &d, sizeof(d));
        for (int i = 0; i < 32; ++i) {
            const int q = static_cast<int>(frand(s) * 255.0f) - 127; // [-127, 127]
            blk[2 + i] = static_cast<uint8_t>(q);
        }
    }
    return buf;
}
static Outputs run_on(ggml_backend_t * backends, int n_backends, ggml_backend_t force, const char * what) {
    // The five tensors are pre-allocated like model weights (NOT graph inputs):
    // the scheduler assigns pre-allocated leaves to their buffer's backend and
    // gallocr does not allocate non-input leaves itself. `force` (CUDA for the
    // GPU run) additionally pins every op node via set_tensor_backend so the
    // whole chain rms_norm -> mul -> 2x mul_mat lands in ONE split — the
    // convert-scratch mechanism only links producers and consumers inside the
    // same backend split.
    ggml_init_params cp_in = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_in = ggml_init(cp_in);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, T);
    ggml_tensor * wn = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, K);
    ggml_tensor * ws = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, K);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_Q8_0, K, N);
    ggml_tensor * w2 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_Q8_0, K, N);

    ggml_backend_t alloc_backend = force != nullptr ? force : backends[n_backends - 1];
    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, alloc_backend);
    if (buf_in == nullptr) {
        fprintf(stderr, "test_convert_scratch: weight buffer alloc failed (%s)\n", what);
        exit(1);
    }

    // compute graph (op nodes) in a no-alloc context
    ggml_init_params cp = { 1 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * normed = ggml_rms_norm(ctx, x, kEps);
    ggml_tensor * cur    = ggml_mul(ctx, normed, ws); // [K, T], broadcast over T
    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, cur);
    ggml_tensor * y2 = ggml_mul_mat(ctx, w2, cur);
    ggml_set_output(y1);
    ggml_set_output(y2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y1);
    ggml_build_forward_expand(gf, y2);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends,
                                                        GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (sched == nullptr) {
        fprintf(stderr, "test_convert_scratch: failed to create scheduler for %s\n", what);
        exit(1);
    }
    if (force != nullptr) {
        // pin every op node so the whole chain lands in one split (the leaves
        // are pre-allocated on `force`'s buffer and assign themselves)
        ggml_backend_sched_set_tensor_backend(sched, normed, force);
        ggml_backend_sched_set_tensor_backend(sched, cur, force);
        ggml_backend_sched_set_tensor_backend(sched, y1, force);
        ggml_backend_sched_set_tensor_backend(sched, y2, force);
    }
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "test_convert_scratch: alloc failed for %s\n", what);
        exit(1);
    }

    // fill the pre-allocated tensors
    uint32_t s = 3407;
    std::vector<float> x_data(static_cast<size_t>(K) * T);
    for (float & v : x_data) v = 2.0f * frand(s) - 1.0f;
    ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
    std::vector<float> wn_data(K), ws_data(K);
    for (int i = 0; i < K; ++i) {
        wn_data[i] = 1.0f + 0.1f * frand(s);
        ws_data[i] = 1.0f + 0.1f * frand(s);
    }
    ggml_backend_tensor_set(wn, wn_data.data(), 0, K * sizeof(float));
    ggml_backend_tensor_set(ws, ws_data.data(), 0, K * sizeof(float));
    const std::vector<uint8_t> w1b = make_q8_0_weights(K, N, 3407u + 1);
    const std::vector<uint8_t> w2b = make_q8_0_weights(K, N, 3407u + 2);
    ggml_backend_tensor_set(w1, w1b.data(), 0, w1b.size());
    ggml_backend_tensor_set(w2, w2b.data(), 0, w2b.size());

    const enum ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "test_convert_scratch: compute failed for %s (%d)\n", what, (int) st);
        exit(1);
    }

    Outputs out;
    out.y1.resize(static_cast<size_t>(N) * T);
    out.y2.resize(static_cast<size_t>(N) * T);
    ggml_backend_tensor_get(y1, out.y1.data(), 0, out.y1.size() * sizeof(float));
    ggml_backend_tensor_get(y2, out.y2.data(), 0, out.y2.size() * sizeof(float));

    // which backend actually ran the graph (debug aid; stays in test output)
    ggml_backend_t rb = ggml_backend_sched_get_tensor_backend(sched, y1);
    fprintf(stderr, "DBG %s: y1 backend=%s n_splits=%d\n", what,
            rb ? ggml_backend_name(rb) : "null", ggml_backend_sched_get_n_splits(sched));

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx);
    ggml_free(ctx_in);
    return out;
}

static double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

} // namespace

int main(int argc, char ** argv) {
    const bool onsite_mode = argc > 1 && std::string(argv[1]) == "--onsite";

    // shipping serve defaults + the stats the assertions parse
    setenv("GGML_CUDA_GRAPH_OPT", "1", 1);
    setenv("GGML_CUDA_QUANT_STATS", "1", 1);
    setenv("GGML_CUDA_CONVERT_SCRATCH", onsite_mode ? "0" : "1", 1);

    // capture the engine's stderr (quant_stats lines) for parsing —
    // TEST_CAPTURE_STDERR=0 disables (debugging: see raw asserts on terminal)
    const char * errfile = "/tmp/test_convert_scratch.stderr";
    if (getenv("TEST_CAPTURE_STDERR") == nullptr || std::string(getenv("TEST_CAPTURE_STDERR")) != "0") {
        if (freopen(errfile, "w", stderr) == nullptr) {
            perror("freopen");
            return 1;
        }
    }

    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cuda == nullptr) {
        printf("FAIL: no CUDA backend\n");
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu == nullptr) {
        printf("FAIL: no CPU backend\n");
        return 1;
    }

    ggml_backend_t cuda_backends[2] = { cuda, cpu };
    const Outputs gpu = run_on(cuda_backends, 2, cuda, "cuda");

    ggml_backend_t cpu_backends[1] = { cpu };
    const Outputs ref = run_on(cpu_backends, 1, nullptr, "cpu");

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);

    // parse the last quant_stats line (flush first: stderr is buffered after
    // the freopen above, and the lines must be on disk before we read them)
    fflush(stderr);
    long long onsite = -1, scratch = -1;
    FILE * f = fopen(errfile, "r");
    if (f != nullptr) {
        char line[256];
        while (fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long o, s2;
            if (sscanf(line, "quant_stats: onsite=%llu scratch=%llu", &o, &s2) == 2) {
                onsite = static_cast<long long>(o);
                scratch = static_cast<long long>(s2);
            }
        }
        fclose(f);
    }

    bool ok = true;
    printf("mode=%s counters: onsite=%lld scratch=%lld\n",
           onsite_mode ? "onsite" : "scratch", onsite, scratch);

    // outputs sane and matching the CPU reference within activation-quant error
    const double r1 = rel_l2(gpu.y1, ref.y1);
    const double r2 = rel_l2(gpu.y2, ref.y2);
    printf("mode output vs CPU: y1 rel-L2=%.3e y2 rel-L2=%.3e\n", r1, r2);
    if (!(r1 < 5e-2) || !(r2 < 5e-2)) {
        printf("FAIL: output mismatch vs CPU reference\n");
        ok = false;
    }
    for (float v : gpu.y1) if (!std::isfinite(v)) { printf("FAIL: non-finite y1\n"); ok = false; break; }
    for (float v : gpu.y2) if (!std::isfinite(v)) { printf("FAIL: non-finite y2\n"); ok = false; break; }

    if (onsite_mode) {
        if (onsite != 2 || scratch != 0) {
            printf("FAIL: expected onsite=2 scratch=0 with CONVERT_SCRATCH=0\n");
            ok = false;
        }
    } else {
        if (onsite != 0 || scratch != 2) {
            printf("FAIL: expected onsite=0 scratch=2 (both matmuls served from the "
                   "producer-written q8_1 scratch)\n");
            ok = false;
        }
    }

    if (ok) {
        printf("PASS\n");
        return 0;
    }
    fflush(stderr);
    printf("FAIL — engine stderr was:\n");
    f = fopen(errfile, "r");
    if (f != nullptr) {
        char line[512];
        while (fgets(line, sizeof(line), f) != nullptr) printf("  %s", line);
        fclose(f);
    }
    return 1;
}
