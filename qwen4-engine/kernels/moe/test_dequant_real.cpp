// test_dequant_real.cpp - validate moe:: decoders against ggml on the REAL
// layer-0 expert weights (all 256 routed experts + shared experts), not just
// random data. Real weights exercise edge cases (e.g. subnormal block scales)
// that random data may miss.
//
// Build (from kernels/moe):
//   g++ -O2 -std=c++17 test_dequant_real.cpp -I../../llama.cpp/ggml/include \
//     -I../../llama.cpp/ggml/src -L../../llama.cpp/build/bin \
//     -lggml-cpu -lggml-base -lggml -Wl,-rpath,$PWD/../../llama.cpp/build/bin \
//     -o test_dequant_real
#define __host__
#define __device__
#include <cstring>
#include <cmath>
#include <cstdio>
#include <vector>
#include <string>
#include "dequant.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

static std::vector<uint8_t> read_file(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { printf("cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(n); fread(b.data(), 1, n, f); fclose(f);
    return b;
}

// dequant one expert slice with moe:: decoder and ggml to_float, return max abs diff
static double check_slice(const uint8_t * buf, size_t nbytes, ggml_type t, int qk, int blk) {
    int nblocks = (int)(nbytes / blk);
    int64_t nelem = (int64_t)nblocks * qk;
    std::vector<float> a(nelem), b(nelem);
    if (t == GGML_TYPE_IQ4_XS) moe::dequant_iq4xs(buf, a.data(), nblocks);
    else if (t == GGML_TYPE_Q4_K) moe::dequant_q4_K(buf, a.data(), nblocks);
    else if (t == GGML_TYPE_Q8_0) moe::dequant_q8_0(buf, a.data(), nblocks);
    ggml_get_type_traits(t)->to_float(buf, b.data(), nelem);
    double mx = 0; for (int64_t i = 0; i < nelem; ++i) mx = std::max(mx, (double)std::fabs(a[i]-b[i]));
    return mx;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    std::string dir = (argc > 1) ? argv[1] : "weights";

    // routed experts: [in, out, 256]; expert e is a contiguous slice
    struct { const char * file; ggml_type t; int qk; int blk; size_t per_expert; } routed[] = {
        { "blk_0_ffn_gate_exps_weight.bin", GGML_TYPE_IQ4_XS, 256, 136, 557056 },   // 512*2048 elems
        { "blk_0_ffn_up_exps_weight.bin",   GGML_TYPE_IQ4_XS, 256, 136, 557056 },
        { "blk_0_ffn_down_exps_weight.bin", GGML_TYPE_Q4_K,   256, 144, 589824 },   // 2048*512 elems
    };
    double worst = 0; int checked = 0;
    for (auto & r : routed) {
        auto buf = read_file(dir + "/" + r.file);
        double tmax = 0;
        for (int e = 0; e < 256; ++e) {
            const uint8_t * p = buf.data() + (size_t)e * r.per_expert;
            double d = check_slice(p, r.per_expert, r.t, r.qk, r.blk);
            tmax = std::max(tmax, d); checked++;
        }
        printf("%-32s 256 experts  max abs diff vs ggml: %g\n", r.file, tmax);
        worst = std::max(worst, tmax);
    }
    // shared experts (Q8_0), whole tensor
    struct { const char * file; } sh[] = {
        { "blk_0_ffn_gate_shexp_weight.bin" }, { "blk_0_ffn_up_shexp_weight.bin" },
        { "blk_0_ffn_down_shexp_weight.bin" },
    };
    for (auto & s : sh) {
        auto buf = read_file(dir + "/" + s.file);
        double d = check_slice(buf.data(), buf.size(), GGML_TYPE_Q8_0, 32, 34);
        printf("%-32s whole        max abs diff vs ggml: %g\n", s.file, d);
        worst = std::max(worst, d);
    }
    printf("\nTOTAL: %d expert-tensors checked, worst abs diff vs ggml = %g  -> %s\n",
           checked, worst, worst == 0 ? "BIT-EXACT" : "MISMATCH");
    return worst == 0 ? 0 : 1;
}
