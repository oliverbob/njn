// fuse_bench.cu - quantify the decode elementwise+quant fusion delta.
//
// Our llama.cpp fork pays for the FFN activation chain as SEPARATE kernels
// (scale/mul, silu, quantize_q8_1); the reference design fuses activation+quant into the
// GEMM epilogue (s8tc_swiglu_q8_fused / s8tc_silu_q8_fused). This microbench
// measures, at decode shapes, the unfused 3-kernel chain vs a single fused
// kernel, to size the port before integrating it.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_89 -o fuse_bench fuse_bench.cu
// Run:   ./fuse_bench
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CU(e) do { cudaError_t _e=(e); if(_e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while(0)

// q8_0-ish: block of 32, fp16 scale, int8 payload. Same blocking llama.cpp uses.
#define BLK 32

// ---- unfused chain: 3 kernels (mul-gate, silu, quantize) ------------------
__global__ void k_gate_mul(const __half* g, const __half* u, __half* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __hmul(g[i], u[i]);
}
__global__ void k_silu(const __half* x, __half* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = __half2float(x[i]); o[i] = __float2half(v / (1.f + __expf(-v))); }
}
__global__ void k_quant(const __half* x, int8_t* q, __half* sc, int n) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x);
    int i = b * BLK;
    if (i >= n) return;
    float mx = 0.f;
    for (int j = 0; j < BLK; ++j) mx = fmaxf(mx, fabsf(__half2float(x[i + j])));
    float s = mx / 127.f; if (s == 0.f) s = 1.f;
    sc[b] = __float2half(s);
    float inv = 1.f / s;
    for (int j = 0; j < BLK; ++j) q[i + j] = (int8_t)lrintf(__half2float(x[i + j]) * inv);
}

// ---- fused: one kernel does silu-mul + q8 quant ---------------------------
__global__ void k_fused(const __half* g, const __half* u, int8_t* q, __half* sc, int n) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x);
    int i = b * BLK;
    if (i >= n) return;
    float mx = 0.f;
    float v[BLK];
    for (int j = 0; j < BLK; ++j) {
        float gv = __half2float(g[i + j]);
        float uv = __half2float(u[i + j]);
        v[j] = (uv / (1.f + __expf(-uv))) * gv;   // silu(up)*gate
        mx = fmaxf(mx, fabsf(v[j]));
    }
    float s = mx / 127.f; if (s == 0.f) s = 1.f;
    sc[b] = __float2half(s);
    float inv = 1.f / s;
    for (int j = 0; j < BLK; ++j) q[i + j] = (int8_t)lrintf(v[j] * inv);
}

int main() {
    const int I = 768;       // intermediate (per-expert FFN inter size, trace order)
    for (int M : {1, 8, 64, 512}) {
        int n = M * I;
        __half *g, *u, *o, *sc; int8_t *q, *q2;
        size_t hb = n * sizeof(__half), qb = (size_t)((n + BLK - 1) / BLK) * BLK;
        CU(cudaMalloc(&g, hb)); CU(cudaMalloc(&u, hb)); CU(cudaMalloc(&o, hb));
        CU(cudaMalloc(&sc, qb)); CU(cudaMalloc(&q, qb)); CU(cudaMalloc(&q2, qb));
        // unfused: 3 launches
        auto unf = [&] {
            int tb = 256;
            k_gate_mul<<<(n + tb - 1) / tb, tb>>>(g, u, o, n);
            k_silu<<<(n + tb - 1) / tb, tb>>>(o, o, n);
            k_quant<<<(qb / BLK + tb - 1) / tb, tb>>>(o, q, sc, n);
        };
        auto fus = [&] {
            int tb = 256;
            k_fused<<<(qb / BLK + tb - 1) / tb, tb>>>(g, u, q2, sc, n);
        };
        cudaEvent_t a, b; CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
        float us_u = 0, us_f = 0; int it = 2000;
        unf(); CU(cudaDeviceSynchronize());
        CU(cudaEventRecord(a)); for (int i = 0; i < it; ++i) unf(); CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b)); CU(cudaEventElapsedTime(&us_u, a, b));
        fus(); CU(cudaDeviceSynchronize());
        CU(cudaEventRecord(a)); for (int i = 0; i < it; ++i) fus(); CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b)); CU(cudaEventElapsedTime(&us_f, a, b));
        printf("M=%4d  unfused3=%7.1fus  fused=%7.1fus  speedup=%4.2fx\n",
               M, us_u * 1000 / it, us_f * 1000 / it, us_u / us_f);
        CU(cudaFree(g)); CU(cudaFree(u)); CU(cudaFree(o)); CU(cudaFree(sc)); CU(cudaFree(q)); CU(cudaFree(q2));
    }
    return 0;
}