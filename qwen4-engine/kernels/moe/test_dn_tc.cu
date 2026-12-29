// test_dn_tc.cu - isolation test for moe_down_tc_kernel (milestone 3 part 2).
// Synthetic single-expert setup: cnt[0] = S (token,slot) pairs, expert 0 only,
// grid 32 blocks (splits 0..31). Host reference dequantizes with dequant_q4_K
// (ggml-verified) and does fp32 dot products. The TC path rounds W and act to
// fp16, so expect rel-L2 ~1e-3; a layout bug shows up as ~0.5.
//
// Build: nvcc -O2 -std=c++17 -arch=sm_89 test_dn_tc.cu -o test_dn_tc
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "dequant.hpp"
#include "moe_kernel.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

// decode probe: dump moe_deq_tile128_q4k output for one (row-block, k-tile)
// and compare against the host dequant of the same tile.
__global__ void probe_decode(const uint8_t* __restrict__ W, int o0, int kt,
                             __half* __restrict__ out) {
    moek::moe_deq_tile128_q4k(W, o0, kt, 288, out, threadIdx.x);
}

static void probe(int argc, char** argv, const std::vector<uint8_t>& wts) {
    const int o0 = (argc > 2) ? atoi(argv[2]) : 0;
    const int kt = (argc > 3) ? atoi(argv[3]) : 0;
    uint8_t* dW; CK(cudaMalloc(&dW, wts.size()));
    CK(cudaMemcpy(dW, wts.data(), wts.size(), cudaMemcpyHostToDevice));
    __half* dOut; CK(cudaMalloc(&dOut, 64 * MOE_TC_LDS * 2));
    probe_decode<<<1, 128>>>(dW, o0, kt, dOut);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<__half> hOut(64 * MOE_TC_LDS);
    CK(cudaMemcpy(hOut.data(), dOut, hOut.size() * 2, cudaMemcpyDeviceToHost));

    // host reference for the same tile
    std::vector<float> row(MOE_FFN);
    int bad = 0;
    for (int dr = 0; dr < 64 && bad < 10; dr++) {
        moe::dequant_q4_K(&wts[(size_t)(o0 + dr) * 288], row.data(), 2);
        if (dr == 0) {
            // raw dump: first 48 bytes of block 0 + per-column comparison
            const uint8_t* b = &wts[(size_t)(o0) * 288];
            printf("bytes[0..47]:");
            for (int i = 0; i < 48; i++) printf(" %02x", b[i]);
            printf("\ncol: kernel vs host (kt=%d)\n", kt);
            for (int c = 0; c < 40; c++) {
                const float kv = __half2float(hOut[0 * MOE_TC_LDS + c]);
                printf("  %2d: %10.6f  %10.6f %s\n", c, kv, row[kt * 128 + c],
                       fabs(kv - row[kt * 128 + c]) < 1e-3f ? "" : "  <-- MISMATCH");
            }
        }
        for (int c = 0; c < 128; c++) {
            const float kv = __half2float(hOut[dr * MOE_TC_LDS + c]);
            const float hv = row[kt * 128 + c];
            if (fabs(kv - hv) > 1e-3f * fmaxf(1.0f, fabs(hv))) {
                printf("MISMATCH row=%d col=%d (k=%d) kernel=%.6f host=%.6f\n",
                       dr, c, kt * 128 + c, kv, hv);
                bad++;
            }
        }
    }
    printf("probe o0=%d kt=%d: %s\n", o0, kt, bad ? "MISMATCHES" : "ok");
}

int main(int argc, char** argv) {
    const int S = (argc > 1) ? atoi(argv[1]) : 8;   // (token,slot) pairs
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> nd(0.0f, 1.0f);

    // ---- synthetic Q4_K weights: 1 expert, 2048 rows x 288 B
    std::vector<uint8_t> wts((size_t)MOE_OUT * 288);
    for (size_t i = 0; i < wts.size(); i++) wts[i] = (uint8_t)(rng() & 0xff);
    // stamp plausible d/dmin halves (small positive) so values stay O(1)
    for (int o = 0; o < MOE_OUT; o++) {
        for (int b = 0; b < 2; b++) {
            uint8_t* blk = &wts[(size_t)o * 288 + b * 144];
            __half dh = __float2half(0.02f + 0.01f * nd(rng));
            __half mh = __float2half(0.01f * nd(rng));
            uint16_t du, mu;
            memcpy(&du, &dh, 2); memcpy(&mu, &mh, 2);
            blk[0] = du & 0xff; blk[1] = du >> 8;
            blk[2] = mu & 0xff; blk[3] = mu >> 8;
        }
    }
    if (argc > 1 && strcmp(argv[1], "probe") == 0) { probe(argc, argv, wts); return 0; }

    // ---- act: S rows x 512, topk_w: S
    std::vector<float> act((size_t)S * MOE_FFN), tw(S);
    for (auto& v : act) v = 0.3f * nd(rng) - 0.15f;
    for (auto& v : tw)  v = nd(rng);

    // ---- host reference: moe[o] = sum_s tw[s] * (act[s] . W[o])
    std::vector<float> wrow(MOE_FFN), ref(MOE_OUT, 0.0f);
    for (int o = 0; o < MOE_OUT; o++) {
        moe::dequant_q4_K(&wts[(size_t)o * 288], wrow.data(), 2);
        float acc = 0.0f;
        for (int s = 0; s < S; s++) {
            const float* a = &act[(size_t)s * MOE_FFN];
            float d = 0.0f;
            for (int k = 0; k < MOE_FFN; k++) d += a[k] * wrow[k];
            acc += tw[s] * d;
        }
        ref[o] = acc;
    }

    // ---- device run
    uint8_t* dW; CK(cudaMalloc(&dW, wts.size()));
    CK(cudaMemcpy(dW, wts.data(), wts.size(), cudaMemcpyHostToDevice));
    float *dA, *dTw, *dMoe;
    int *dCnt, *dBuck;
    CK(cudaMalloc(&dA, act.size() * 4));
    CK(cudaMemcpy(dA, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dTw, S * 4));
    CK(cudaMemcpy(dTw, tw.data(), S * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dCnt, 4));
    int cnt0 = S;
    CK(cudaMemcpy(dCnt, &cnt0, 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dBuck, MOE_MAXT * 4));
    std::vector<int> buck(MOE_MAXT, 0);
    for (int s = 0; s < S; s++) buck[s] = s;      // packed = token*8+slot, token 0
    CK(cudaMemcpy(dBuck, buck.data(), buck.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dMoe, MOE_OUT * 4));
    CK(cudaMemset(dMoe, 0, MOE_OUT * 4));

    // TC path: 32 splits of expert 0
    moek::moe_down_tc_kernel<<<32, 128, MOE_DN_TC_SMEM>>>(
        dW, dA, dTw, dCnt, dBuck, dMoe, 1);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> got(MOE_OUT);
    CK(cudaMemcpy(got.data(), dMoe, MOE_OUT * 4, cudaMemcpyDeviceToHost));

    // scalar path for reference cross-check
    CK(cudaMemset(dMoe, 0, MOE_OUT * 4));
    moek::moe_down_kernel<<<8, 256>>>(dW, dA, dTw, dCnt, dBuck, dMoe, 8, INT_MAX);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> got2(MOE_OUT);
    CK(cudaMemcpy(got2.data(), dMoe, MOE_OUT * 4, cudaMemcpyDeviceToHost));

    auto rl = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0, den = 0, ma = 0;
        for (size_t i = 0; i < a.size(); i++) {
            double d = fabs((double)a[i] - b[i]);
            num += d * d; den += (double)b[i] * b[i];
            if (d > ma) ma = d;
        }
        return std::vector<double>{den > 0 ? std::sqrt(num / den) : 0.0, ma};
    };
    auto r1 = rl(got, ref), r2 = rl(got2, ref);
    printf("S=%d  TC-down  vs ref: rel-L2=%.3e maxabs=%.3e\n", S, r1[0], r1[1]);
    printf("S=%d  scalar   vs ref: rel-L2=%.3e maxabs=%.3e\n", S, r2[0], r2[1]);

    // error pattern: per 64-row block rel-L2 (localizes structured bugs)
    if (r1[0] > 1e-2) {
        printf("per-64-row-block rel-L2 (TC vs ref):\n");
        for (int b0 = 0; b0 < MOE_OUT; b0 += 64) {
            double num = 0, den = 0;
            for (int o = b0; o < b0 + 64; o++) {
                double d = got[o] - ref[o];
                num += d * d; den += (double)ref[o] * ref[o];
            }
            printf("  rows %4d-%4d: %.3e\n", b0, b0 + 63,
                   den > 0 ? std::sqrt(num / den) : 0.0);
        }
    }
    return (r1[0] < 5e-3 && r2[0] < 5e-3) ? 0 : 1;
}