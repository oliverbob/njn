// test_moe.cu - correctness + benchmark driver for the layer-0 MoE CUDA kernel.
//
// Builds the full-float reference (f32 dequantized weights, f32 activations,
// f32 accumulation - the reference defined in KERNEL.md) on the host, runs the
// CUDA kernel over the test matrix {1,2,4,8,64,512,2048} x {balanced, worst
// (all-tokens-one-expert-group) routing}, and checks rel-L2 < 5e-3.
// Also validates against the captured llama.cpp tensors in ref/ (layout checks;
// the captured outputs used int8 activations, so agreement there is ~1e-2, not
// exact - see KERNEL.md "Precision").
//
// Build: ./build_moe.sh   Run: ./test_moe [test|bench] [weights-dir=weights]
#define MOE_DEVICE 1
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <algorithm>
#include <numeric>
#include <random>
#include <cuda_runtime.h>
#include <array>
#include <set>
#include <climits>
#include "moe_kernel.cuh"

#define CU(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, #e, \
            cudaGetErrorString(_e)); exit(1); } } while (0)
#define CK(cond) do if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } while (0)

static const int RS_GU = 8;   // gateup row splits per expert
static const int RS_DN = 8;   // down row splits per expert

// ---------------------------------------------------------------- weights ----
struct Weights {
    std::vector<uint8_t> gate_inp;     // F32 [256][2048] expert-major rows
    std::vector<uint8_t> gate_inp_sh;  // F32 [2048]
    std::vector<uint8_t> gate_exps;    // IQ4_XS [e][o=512][in=2048]
    std::vector<uint8_t> up_exps;
    std::vector<uint8_t> down_exps;    // Q4_K  [e][o=2048][in=512]
    std::vector<uint8_t> gate_sh;      // Q8_0 [o=512][in=2048]
    std::vector<uint8_t> up_sh;
    std::vector<uint8_t> down_sh;      // Q8_0 [o=2048][in=512]
};

static std::vector<uint8_t> read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v(n);
    if (n && fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}

static Weights load_weights(const std::string& dir) {
    Weights w;
    w.gate_inp    = read_file(dir + "/blk_0_ffn_gate_inp_weight.bin");
    w.gate_inp_sh = read_file(dir + "/blk_0_ffn_gate_inp_shexp_weight.bin");
    w.gate_exps   = read_file(dir + "/blk_0_ffn_gate_exps_weight.bin");
    w.up_exps     = read_file(dir + "/blk_0_ffn_up_exps_weight.bin");
    w.down_exps   = read_file(dir + "/blk_0_ffn_down_exps_weight.bin");
    w.gate_sh     = read_file(dir + "/blk_0_ffn_gate_shexp_weight.bin");
    w.up_sh       = read_file(dir + "/blk_0_ffn_up_shexp_weight.bin");
    w.down_sh     = read_file(dir + "/blk_0_ffn_down_shexp_weight.bin");
    // sanity: sizes from meta.json / KERNEL.md
    CK(w.gate_inp.size()    == 2048 * 256 * 4);
    CK(w.gate_inp_sh.size() == 2048 * 4);
    CK(w.gate_exps.size()   == (size_t)256 * 512 * 1088);
    CK(w.up_exps.size()     == (size_t)256 * 512 * 1088);
    CK(w.down_exps.size()   == (size_t)256 * 2048 * 288);
    CK(w.gate_sh.size()     == 512 * 2176);
    CK(w.up_sh.size()       == 512 * 2176);
    CK(w.down_sh.size()     == 2048 * 544);
    return w;
}

// ------------------------------------------------- host full-float reference --
struct ExpertF32 {
    std::vector<float> gate;   // [512][2048] (out, in)
    std::vector<float> up;     // [512][2048]
    std::vector<float> down;   // [2048][512] (out, in)
};

struct RefCache {
    std::mutex mu;
    std::unordered_map<int, ExpertF32> m;
    const Weights* w;
    explicit RefCache(const Weights* w_) : w(w_) {}
    const ExpertF32& get(int e) {
        std::lock_guard<std::mutex> g(mu);
        auto it = m.find(e);
        if (it != m.end()) return it->second;
        ExpertF32 x;
        x.gate.resize(512 * 2048); x.up.resize(512 * 2048); x.down.resize(2048 * 512);
        for (int o = 0; o < 512; o++) {
            moe::dequant_iq4xs(&w->gate_exps[(size_t)(e * 512 + o) * 1088],
                               &x.gate[(size_t)o * 2048], 8);
            moe::dequant_iq4xs(&w->up_exps[(size_t)(e * 512 + o) * 1088],
                               &x.up[(size_t)o * 2048], 8);
        }
        for (int o = 0; o < 2048; o++)
            moe::dequant_q4_K(&w->down_exps[(size_t)(e * 2048 + o) * 288],
                              &x.down[(size_t)o * 512], 2);
        return m.emplace(e, std::move(x)).first->second;
    }
};

struct SharedF32 {
    std::vector<float> gate, up;   // [512][2048]
    std::vector<float> down;       // [2048][512]
    std::vector<float> wsh;        // [2048]
};

static SharedF32 make_shared_f32(const Weights& w) {
    SharedF32 s;
    s.gate.resize(512 * 2048); s.up.resize(512 * 2048); s.down.resize(2048 * 512);
    std::vector<float> tmp(2048);
    for (int o = 0; o < 512; o++) {
        moe::dequant_q8_0(&w.gate_sh[(size_t)o * 2176], tmp.data(), 64);
        memcpy(&s.gate[(size_t)o * 2048], tmp.data(), 2048 * 4);
        moe::dequant_q8_0(&w.up_sh[(size_t)o * 2176], tmp.data(), 64);
        memcpy(&s.up[(size_t)o * 2048], tmp.data(), 2048 * 4);
    }
    std::vector<float> tmp2(512);
    for (int o = 0; o < 2048; o++) {
        moe::dequant_q8_0(&w.down_sh[(size_t)o * 544], tmp2.data(), 16);
        memcpy(&s.down[(size_t)o * 512], tmp2.data(), 512 * 4);
    }
    s.wsh.resize(2048);
    memcpy(s.wsh.data(), w.gate_inp_sh.data(), 2048 * 4);
    return s;
}

struct RefResult {
    std::vector<int> topk_ids;    // [T*8]
    std::vector<float> topk_w;       // [T*8]
    std::vector<float> out;          // [T*2048]
    std::vector<float> moe;          // [T*2048] routed-only part (debug)
    std::vector<float> shpart;       // [T*2048] gate*shared part (debug)
};

static void ref_forward(const Weights& w, RefCache& cache, const SharedF32& sh,
                        const float* X, int T, RefResult& r) {
    const float* W = reinterpret_cast<const float*>(w.gate_inp.data()); // W[e*2048+i]
    r.topk_ids.assign((size_t)T * 8, 0);
    r.topk_w.assign((size_t)T * 8, 0);
    r.out.assign((size_t)T * 2048, 0);
    r.moe.assign((size_t)T * 2048, 0);
    r.shpart.assign((size_t)T * 2048, 0);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        std::vector<float> act(512), moe(2048), gsh(512), sout(2048);  // thread-local
        const float* x = X + (size_t)t * 2048;
        float logits[256];
        for (int e = 0; e < 256; e++) {
            const float* wr = W + (size_t)e * 2048;
            float s = 0.f;
            for (int i = 0; i < 2048; i++) s += wr[i] * x[i];
            logits[e] = s;
        }
        float m = logits[0];
        for (int e = 1; e < 256; e++) m = fmaxf(m, logits[e]);
        float sum = 0.f;
        for (int e = 0; e < 256; e++) { logits[e] = expf(logits[e] - m); sum += logits[e]; }
        for (int e = 0; e < 256; e++) logits[e] /= sum;
        int idx[256];
        std::iota(idx, idx + 256, 0);
        std::stable_sort(idx, idx + 256, [&](int a, int b) {
            return logits[a] > logits[b];   // ties: stable_sort keeps lower idx first
        });
        float raww[8], wsum = 0.f;
        for (int k = 0; k < 8; k++) { raww[k] = logits[idx[k]]; wsum += raww[k]; }
        const float denom = fmaxf(wsum, MOE_WNORM_EPS);
        for (int k = 0; k < 8; k++) {
            r.topk_ids[(size_t)t * 8 + k] = idx[k];
            r.topk_w[(size_t)t * 8 + k] = raww[k] / denom;
        }
        std::fill(moe.begin(), moe.end(), 0.f);
        for (int k = 0; k < 8; k++) {
            const int e = idx[k];
            const ExpertF32& ex = cache.get(e);
            for (int o = 0; o < 512; o++) {
                const float* gr = &ex.gate[(size_t)o * 2048];
                const float* ur = &ex.up[(size_t)o * 2048];
                float g = 0.f, u = 0.f;
                for (int i = 0; i < 2048; i++) { g += gr[i] * x[i]; u += ur[i] * x[i]; }
                act[o] = (g / (1.0f + expf(-g))) * u;
            }
            const float wk = r.topk_w[(size_t)t * 8 + k];
            for (int o = 0; o < 2048; o++) {
                const float* dr = &ex.down[(size_t)o * 512];
                float s = 0.f;
                for (int i = 0; i < 512; i++) s += dr[i] * act[i];
                moe[o] += wk * s;
            }
        }
        // shared expert
        float gsc = 0.f;
        for (int i = 0; i < 2048; i++) gsc += sh.wsh[i] * x[i];
        const float gate = 1.0f / (1.0f + expf(-gsc));
        for (int o = 0; o < 512; o++) {
            const float* gr = &sh.gate[(size_t)o * 2048];
            const float* ur = &sh.up[(size_t)o * 2048];
            float g = 0.f, u = 0.f;
            for (int i = 0; i < 2048; i++) { g += gr[i] * x[i]; u += ur[i] * x[i]; }
            gsh[o] = (g / (1.0f + expf(-g))) * u;
        }
        for (int o = 0; o < 2048; o++) {
            const float* dr = &sh.down[(size_t)o * 512];
            float s = 0.f;
            for (int i = 0; i < 512; i++) s += dr[i] * gsh[i];
            sout[o] = s;
        }
        for (int i = 0; i < 2048; i++) {
            r.out[(size_t)t * 2048 + i] = moe[i] + gate * sout[i];
            r.moe[(size_t)t * 2048 + i] = moe[i];
            r.shpart[(size_t)t * 2048 + i] = gate * sout[i];
        }
    }
}

// ------------------------------------------------------------- device side ----
struct DevBufs {
    float *X, *Wt, *topk_w, *wsh;
    int   *topk_ids, *cnt, *bucket;
    float *act, *moe, *out;
    uint8_t *gate_exps, *up_exps, *down_exps;
    uint8_t *gate_sh, *up_sh, *down_sh;
};

static void dev_alloc(DevBufs& d, const Weights& w, int Tmax) {
    CU(cudaMalloc(&d.X,        (size_t)Tmax * 2048 * 4));
    CU(cudaMalloc(&d.Wt,       (size_t)2048 * 256 * 4));
    CU(cudaMalloc(&d.topk_ids, (size_t)Tmax * 8 * 4));
    CU(cudaMalloc(&d.topk_w,   (size_t)Tmax * 8 * 4));
    CU(cudaMalloc(&d.cnt,      256 * 4));
    CU(cudaMalloc(&d.bucket,   256 * (size_t)Tmax * 4));
    CU(cudaMalloc(&d.act,      (size_t)Tmax * 8 * 512 * 4));   // per (token, slot)
    CU(cudaMalloc(&d.moe,      (size_t)Tmax * 2048 * 4));
    CU(cudaMalloc(&d.out,      (size_t)Tmax * 2048 * 4));
    CU(cudaMalloc((void**)&d.gate_exps, w.gate_exps.size()));
    CU(cudaMalloc((void**)&d.up_exps,   w.up_exps.size()));
    CU(cudaMalloc((void**)&d.down_exps, w.down_exps.size()));
    CU(cudaMalloc((void**)&d.gate_sh,   w.gate_sh.size()));
    CU(cudaMalloc((void**)&d.up_sh,     w.up_sh.size()));
    CU(cudaMalloc((void**)&d.down_sh,   w.down_sh.size()));
    CU(cudaMalloc((void**)&d.wsh,       w.gate_inp_sh.size()));
    CU(cudaMemcpy(d.gate_exps, w.gate_exps.data(), w.gate_exps.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.up_exps,   w.up_exps.data(),   w.up_exps.size(),   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.down_exps, w.down_exps.data(), w.down_exps.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.gate_sh,   w.gate_sh.data(),   w.gate_sh.size(),   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.up_sh,     w.up_sh.data(),     w.up_sh.size(),     cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.down_sh,   w.down_sh.data(),   w.down_sh.size(),   cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.wsh, w.gate_inp_sh.data(), w.gate_inp_sh.size(), cudaMemcpyHostToDevice));
}

static void run_kernel(DevBufs& d, int T, int tc_min_gu, int tc_min_dn);
// one-threshold convenience: same tc_min for gate/up and down
static void run_kernel(DevBufs& d, int T, int tc_min = INT_MAX) {
    run_kernel(d, T, tc_min, tc_min);
}

static void run_kernel(DevBufs& d, int T, int tc_min_gu, int tc_min_dn) {
    CU(cudaMemsetAsync(d.cnt, 0, 256 * 4));
    moek::moe_router_kernel<<<(T + 15) / 16, 256>>>(
        d.Wt, d.X, T, d.topk_ids, d.topk_w, d.cnt, d.bucket);
    // tc_min = tokens-per-expert at/which the TC kernel takes over:
    //   INT_MAX -> scalar only (historical behavior)
    //   1       -> TC for every non-empty expert
    moek::moe_gateup_kernel<<<256 * RS_GU, 256>>>(
        d.gate_exps, d.up_exps, d.X, d.cnt, d.bucket, d.act, RS_GU, tc_min_gu);
    moek::moe_gateup_tc_kernel<<<256 * 8, 128, MOE_TC_SMEM>>>(
        d.gate_exps, d.up_exps, d.X, d.cnt, d.bucket, d.act, tc_min_gu);
    CU(cudaMemsetAsync(d.moe, 0, (size_t)T * 2048 * 4));
    moek::moe_down_kernel<<<256 * RS_DN, 256>>>(
        d.down_exps, d.act, d.topk_w, d.cnt, d.bucket, d.moe, RS_DN, tc_min_dn);
    // 34,816 B dynamic smem < 48 KB default limit: no cudaFuncSetAttribute needed
    moek::moe_down_tc_kernel<<<256 * 32, 128, MOE_DN_TC_SMEM>>>(
        d.down_exps, d.act, d.topk_w, d.cnt, d.bucket, d.moe, tc_min_dn);
    moek::moe_shared_kernel<<<(T + MOE_SH_BT - 1) / MOE_SH_BT, 256>>>(
        d.X, d.gate_sh, d.up_sh, d.down_sh, d.wsh, d.moe, d.out, T);
    CU(cudaGetLastError());
}

// host-prep: transpose gate_inp [e][i] -> Wt[i][e] for coalesced router reads
static void prep_Wt(std::vector<float>& Wt, const Weights& w) {
    const float* W = reinterpret_cast<const float*>(w.gate_inp.data());
    Wt.assign((size_t)2048 * 256, 0.f);
    for (int e = 0; e < 256; e++)
        for (int i = 0; i < 2048; i++)
            Wt[(size_t)i * 256 + e] = W[(size_t)e * 2048 + i];
}

// ------------------------------------------------------- captured (ref/) -----
// ggml dump format: <i32 nd><i32 type><i64 ne[4]><...pad...><u64 nbytes><data>
// (header 48 bytes; data length = nbytes; first ggml dim fastest.)
struct CapT { std::vector<float> d; int ne0 = 0, ne1 = 0; };

static CapT load_cap(const std::string& dir, const char* name) {
    std::vector<uint8_t> b = read_file(dir + "/" + name + ".bin");
    int nd, typ; memcpy(&nd, &b[0], 4); memcpy(&typ, &b[4], 4);
    int64_t ne[4]; memcpy(ne, &b[8], 32);
    uint64_t nb; memcpy(&nb, &b[40], 8);
    CapT c; c.ne0 = (int)ne[0]; c.ne1 = nd > 1 ? (int)ne[1] : 1;
    c.d.resize(nb / 4);
    memcpy(c.d.data(), &b[48], nb);
    CK(typ == 0);  // F32 only
    return c;
}

// topk capture is a strided view: [0:8) = argsort[0:8, tok0], [256:264) = tok1
static void load_cap_topk(const std::string& dir, int out[2][8]) {
    std::vector<uint8_t> b = read_file(dir + "/ffn_moe_topk-0.bin");
    const int32_t* arr = reinterpret_cast<const int32_t*>(&b[48]);
    for (int t = 0; t < 2; t++)
        for (int k = 0; k < 8; k++) out[t][k] = arr[t * 256 + k];
}

static double rel_l2(const float* a, const float* b, size_t n, double* maxabs = nullptr) {
    double num = 0, den = 0, ma = 0;
    for (size_t i = 0; i < n; i++) {
        double df = fabs((double)a[i] - b[i]);
        num += df * df; den += (double)b[i] * b[i];
        if (df > ma) ma = df;
    }
    if (maxabs) *maxabs = ma;
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Layout checks against captured llama.cpp tensors. llama.cpp ran int8
// activations, so expect ~1e-2 (not 0) for these; O(1) errors mean a wrong
// byte layout. The pass/fail gate is kernel-vs-full-float-reference below.
static void check_captured(const std::string& refdir, const Weights& w,
                           RefCache& cache, const SharedF32& shf,
                           const float* X2 /* [2][2048] */,
                           const RefResult& rr) {
    // FFN input = the 2nd hc_mixed occurrence (KERNEL.md attempt-log item 5)
    CapT xcap = load_cap(refdir, "hc_mixed-0__1");
    double xd = rel_l2(X2, xcap.d.data(), 2 * 2048);
    printf("[cap] input x vs hc_mixed-0            rel-L2=%.3e (must be ~0)\n", xd);
    CK(xd < 1e-5);

    int cap_topk[2][8];
    load_cap_topk(refdir, cap_topk);
    for (int t = 0; t < 2; t++) {
        std::set<int> a(cap_topk[t], cap_topk[t] + 8);
        std::set<int> b(rr.topk_ids.begin() + t * 8, rr.topk_ids.begin() + t * 8 + 8);
        printf("[cap] tok %d top-8 set vs llama.cpp: %s\n", t, a == b ? "MATCH" : "MISMATCH");
        CK(a == b);
    }

    // gate layout: captured ffn_moe_gate ne=[512,8,2] -> (o,s,t) at o+512s+4096t
    CapT gcap = load_cap(refdir, "ffn_moe_gate-0");
    CapT dcap = load_cap(refdir, "ffn_moe_down-0");   // ne=[2048,8,2] -> i+2048s+16384t
    double gnum = 0, gden = 0, dnum = 0, dden = 0;   // rel-L2 accumulators
    std::vector<float> act(512);
    for (int t = 0; t < 2; t++) {
        const float* x = X2 + t * 2048;
        for (int s = 0; s < 8; s++) {
            const ExpertF32& ex = cache.get(rr.topk_ids[t * 8 + s]);
            // gate outputs (layout probe); act = silu(gate) * up
            for (int o = 0; o < 512; o++) {
                const float* gr = &ex.gate[(size_t)o * 2048];
                const float* ur = &ex.up[(size_t)o * 2048];
                float g = 0, u = 0;
                for (int i = 0; i < 2048; i++) { g += gr[i] * x[i]; u += ur[i] * x[i]; }
                act[o] = (g / (1 + expf(-g))) * u;
                float cap = gcap.d[(size_t)o + 512 * s + 4096 * t];
                double df = (double)g - cap;
                gnum += df * df; gden += (double)cap * cap;
            }
            // down outputs: down_row . act  (captured ne=[2048,8,2])
            for (int i = 0; i < 2048; i++) {
                const float* dr = &ex.down[(size_t)i * 512];
                float ds = 0;
                for (int j = 0; j < 512; j++) ds += dr[j] * act[j];
                float cap = dcap.d[(size_t)i + 2048 * s + 16384 * t];
                double df = (double)ds - cap;
                dnum += df * df; dden += (double)cap * cap;
            }
        }
    }
    double gerr = gden > 0 ? std::sqrt(gnum / gden) : std::sqrt(gnum);
    double derr = dden > 0 ? std::sqrt(dnum / dden) : std::sqrt(dnum);
    printf("[cap] gate layout rel-L2 vs captured = %.3e (expect ~1e-2, int8 acts)\n", gerr);
    printf("[cap] down layout rel-L2 vs captured = %.3e (expect ~1e-2)\n", derr);
    CK(gerr < 0.1 && derr < 0.1);

    // shared expert + full output vs captured (informational; int8 acts -> ~1e-2)
    CapT shcap = load_cap(refdir, "ffn_shexp-0");
    CapT fcap = load_cap(refdir, "ffn_out-0");
    std::vector<float> shonly(2 * 2048);
    for (int t = 0; t < 2; t++) {
        const float* x = X2 + t * 2048;
        std::vector<float> gsh(512);
        for (int o = 0; o < 512; o++) {
            const float* gr = &shf.gate[(size_t)o * 2048];
            const float* ur = &shf.up[(size_t)o * 2048];
            float g = 0, u = 0;
            for (int i = 0; i < 2048; i++) { g += gr[i] * x[i]; u += ur[i] * x[i]; }
            gsh[o] = (g / (1 + expf(-g))) * u;
        }
        for (int o = 0; o < 2048; o++) {
            const float* dr = &shf.down[(size_t)o * 512];
            float s = 0;
            for (int i = 0; i < 512; i++) s += dr[i] * gsh[i];
            shonly[t * 2048 + o] = s;
        }
    }
    double sd = rel_l2(shonly.data(), shcap.d.data(), 2 * 2048);
    double fd = rel_l2(rr.out.data(), fcap.d.data(), 2 * 2048);
    printf("[cap] shared-expert out vs captured ffn_shexp  rel-L2=%.3e (expect ~1e-2)\n", sd);
    printf("[cap] full ffn_out    vs captured ffn_out     rel-L2=%.3e (expect ~1e-2)\n", fd);
    // part-level isolation
    CapT moecap = load_cap(refdir, "ffn_moe_out-0");
    CapT gatedcap = load_cap(refdir, "ffn_shexp_gated-0");
    double md = rel_l2(rr.moe.data(), moecap.d.data(), 2 * 2048);
    double gd = rel_l2(rr.shpart.data(), gatedcap.d.data(), 2 * 2048);
    printf("[cap] moe part    vs captured ffn_moe_out    rel-L2=%.3e\n", md);
    printf("[cap] shared part vs captured ffn_shexp_gated rel-L2=%.3e\n", gd);
    CK(sd < 0.1 && fd < 0.1);
}

// ------------------------------------------------------------------- main ----
static std::vector<float> make_balanced(int T, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> x((size_t)T * 2048);
    for (auto& v : x) v = nd(rng);
    return x;
}

// worst case: every token routed through the same expert group (e0 dominant)
static std::vector<float> make_worst(const Weights& w, int T, std::mt19937& rng,
                                     const float* Wrow_e0) {
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> x((size_t)T * 2048);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < 2048; i++)
            x[(size_t)t * 2048 + i] = 3.0f * Wrow_e0[i] + nd(rng);
    return x;
}

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "test";
    const std::string wdir = (argc > 2) ? argv[2] : "weights";
    const std::string refdir = "ref";

    printf("loading weights from %s ...\n", wdir.c_str());
    Weights w = load_weights(wdir);
    RefCache cache(&w);
    SharedF32 shf = make_shared_f32(w);

    std::vector<float> Wt;
    prep_Wt(Wt, w);

    DevBufs d{};
    dev_alloc(d, w, MOE_MAXT);
    CU(cudaMemcpy(d.Wt, Wt.data(), Wt.size() * 4, cudaMemcpyHostToDevice));
    // TC gate/up kernel needs 52,224 B dynamic smem (> 48 KB default limit)
    CU(cudaFuncSetAttribute(moek::moe_gateup_tc_kernel,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            MOE_TC_SMEM));

    const float* Wraw = reinterpret_cast<const float*>(w.gate_inp.data());
    std::mt19937 rng(1234);

    // ---- captured-tensor checks (real llama.cpp activations, T=2) ----
    {
        CapT xc = load_cap(refdir, "hc_mixed-0__1");   // FFN input (2nd occurrence)
        std::vector<float> X2 = xc.d;   // [2][2048], token-major
        RefResult rr;
        ref_forward(w, cache, shf, X2.data(), 2, rr);
        check_captured(refdir, w, cache, shf, X2.data(), rr);

        CU(cudaMemcpy(d.X, X2.data(), X2.size() * 4, cudaMemcpyHostToDevice));
        run_kernel(d, 2);
        std::vector<float> kout(2 * 2048);
        CU(cudaMemcpy(kout.data(), d.out, kout.size() * 4, cudaMemcpyDeviceToHost));
        double ma = 0;
        double rl = rel_l2(kout.data(), rr.out.data(), 2 * 2048, &ma);
        printf("[captured x] kernel vs full-float ref: rel-L2=%.3e maxabs=%.3e -> %s\n",
               rl, ma, rl < 5e-3 ? "PASS" : "FAIL");
        if (mode != "debug") CK(rl < 5e-3);
    }

    // ---- debug: stage-by-stage dump on the captured 2-token input ----
    if (mode == "debug") {
        CapT xc = load_cap(refdir, "hc_mixed-0__1");
        std::vector<float> X2 = xc.d;
        RefResult rr;
        ref_forward(w, cache, shf, X2.data(), 2, rr);
        CU(cudaMemcpy(d.X, X2.data(), X2.size() * 4, cudaMemcpyHostToDevice));
        run_kernel(d, 2);

        std::vector<int> kid(16), kcnt(256, -1);
        std::vector<float> kw(16), kact(2 * 8 * 512), kmoe(2 * 2048), kout(2 * 2048);
        CU(cudaMemcpy(kid.data(), d.topk_ids, 16 * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(kw.data(), d.topk_w, 16 * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(kact.data(), d.act, 2 * 8 * 512 * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(kmoe.data(), d.moe, 2 * 2048 * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(kout.data(), d.out, 2 * 2048 * 4, cudaMemcpyDeviceToHost));

        printf("topk_ids kernel :"); for (int i = 0; i < 16; i++) printf(" %d", kid[i]); printf("\n");
        printf("topk_ids ref    :"); for (int i = 0; i < 16; i++) printf(" %d", rr.topk_ids[i]); printf("\n");
        printf("topk_w   kernel :"); for (int i = 0; i < 16; i++) printf(" %.6f", kw[i]); printf("\n");
        printf("topk_w   ref    :"); for (int i = 0; i < 16; i++) printf(" %.6f", rr.topk_w[i]); printf("\n");
        // reference act: per (token, slot), the slot expert's swiglu
        std::vector<float> ract(2 * 8 * 512, 0.f);
        for (int t = 0; t < 2; t++) {
            const float* x = X2.data() + t * 2048;
            for (int s = 0; s < 8; s++) {
                const ExpertF32& ex = cache.get(rr.topk_ids[t * 8 + s]);
                for (int o = 0; o < 512; o++) {
                    const float* gr = &ex.gate[(size_t)o * 2048];
                    const float* ur = &ex.up[(size_t)o * 2048];
                    float g = 0, u = 0;
                    for (int i = 0; i < 2048; i++) { g += gr[i] * x[i]; u += ur[i] * x[i]; }
                    ract[(t * 8 + s) * 512 + o] = (g / (1 + expf(-g))) * u;
                }
            }
        }
        double ar = rel_l2(kact.data(), ract.data(), 2 * 8 * 512);
        double mr = rel_l2(kmoe.data(), rr.moe.data(), 2 * 2048);
        double orr = rel_l2(kout.data(), rr.out.data(), 2 * 2048);
        printf("act  rel-L2 (kernel vs ref) = %.3e\n", ar);
        printf("moe  rel-L2 (kernel vs ref) = %.3e\n", mr);
        printf("out  rel-L2 (kernel vs ref) = %.3e\n", orr);
        return 0;
    }

    if (mode == "bench") {
        // timing: balanced routing, warmup + median of 10, cuda events.
        // gate/up and down paths measured per T (scalar / TC-for-all /
        // TC-down-only) so the tokens/expert crossover can be read off.
        printf("\n== timing (balanced routing; needs an idle GPU for valid numbers) ==\n");
        cudaEvent_t ev0, ev1;
        CU(cudaEventCreate(&ev0)); CU(cudaEventCreate(&ev1));
        for (int T : {1, 8, 64, 512, 2048}) {
            std::vector<float> x = make_balanced(T, rng);
            CU(cudaMemcpy(d.X, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            struct { const char* name; int gu, dn; } variants[3] = {
                { "scalar", INT_MAX, INT_MAX },
                { "tc-all", 1, 1 },
                { "tc-dn",  INT_MAX, 1 },
            };
            for (auto& v : variants) {
                for (int i = 0; i < 3; i++) run_kernel(d, T, v.gu, v.dn);
                std::vector<float> ms;
                for (int i = 0; i < 10; i++) {
                    CU(cudaEventRecord(ev0));
                    run_kernel(d, T, v.gu, v.dn);
                    CU(cudaEventRecord(ev1));
                    CU(cudaEventSynchronize(ev1));
                    float f = 0; CU(cudaEventElapsedTime(&f, ev0, ev1));
                    ms.push_back(f);
                }
                std::sort(ms.begin(), ms.end());
                printf("T=%-5d %-8s median=%8.3f ms  min=%8.3f ms\n",
                       T, v.name, ms[ms.size() / 2], ms[0]);
            }
        }
        return 0;
    }

    // ---- correctness matrix ----
    struct Case { int T; const char* kind; };
    const Case cases[] = {
        {1, "balanced"}, {2, "balanced"}, {4, "balanced"}, {8, "balanced"},
        {64, "balanced"}, {512, "balanced"}, {2048, "balanced"},
        {1, "worst"}, {64, "worst"}, {2048, "worst"},
    };
    int fails = 0;
    printf("\n== correctness matrix (tolerance: rel-L2 < 5e-3) ==\n");
    // dispatch modes: scalar-only (historical), TC for every non-empty expert,
    // mixed (experts with >= 64 tokens go TC - exercises the threshold itself),
    // plus isolated gate/up-only and down-only TC (localizes a failing path)
    struct Mode { const char* name; int gu, dn; };
    const Mode modes[5] = {
        { "scalar", INT_MAX, INT_MAX },
        { "tc-all", 1, 1 },
        { "tc-mix", 64, 64 },
        { "tc-gu",  1, INT_MAX },
        { "tc-dn",  INT_MAX, 1 },
    };
    for (const Case& c : cases) {
        std::vector<float> x;
        if (c.kind[0] == 'b') x = make_balanced(c.T, rng);
        else {
            const int e0 = 7;
            x = make_worst(w, c.T, rng, Wraw + (size_t)e0 * 2048);
        }
        CU(cudaMemcpy(d.X, x.data(), x.size() * 4, cudaMemcpyHostToDevice));

        RefResult rr;
        ref_forward(w, cache, shf, x.data(), c.T, rr);

        for (int m = 0; m < 5; m++) {
            run_kernel(d, c.T, modes[m].gu, modes[m].dn);
            std::vector<float> kout((size_t)c.T * 2048);
            CU(cudaMemcpy(kout.data(), d.out, kout.size() * 4, cudaMemcpyDeviceToHost));
            double ma = 0;
            double rl = rel_l2(kout.data(), rr.out.data(), kout.size(), &ma);
            bool ok = rl < 5e-3;
            if (!ok) fails++;
            printf("T=%-5d %-8s %-8s rel-L2=%.3e maxabs=%.3e  %s\n",
                   c.T, c.kind, modes[m].name, rl, ma, ok ? "PASS" : "FAIL");
        }
        // worst-case sanity: all tokens must share the same top-8 set
        if (c.kind[0] == 'w' && c.T > 1) {
            std::set<int> s0(rr.topk_ids.begin(), rr.topk_ids.begin() + 8);
            bool same = true;
            for (int t = 1; t < c.T; t++) {
                std::set<int> st(rr.topk_ids.begin() + t * 8, rr.topk_ids.begin() + t * 8 + 8);
                if (st != s0) { same = false; break; }
            }
            printf("          (all tokens same top-8: %s)\n", same ? "yes" : "NO");
        }
    }
    printf("\n%s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILURES", fails);
    return fails == 0 ? 0 : 1;
}