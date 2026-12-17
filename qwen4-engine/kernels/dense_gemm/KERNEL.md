# dense_gemm — seppia dense q8 GEMV port (first kernel port)

**Status: PORTED + GPU-VERIFIED (correctness gate passed 2026-12-18).**
Semantics-faithful to upstream seppia; bench numbers in the status log
below. Fork integration not started (see Next).

## What this is

The first concrete port from the seppia implementation into sophia-njn, per
`SEPIA_PORT_PLAN.md` → "Consolidated read": *"the next concrete kernel port
is the dense fused-fp-activation int8 GEMV … the largest remaining
kernel-level win."*

Target problem (window-10 trace analysis): the fork's Q8_0 MMVQ path launches
one separate `quantize_q8_1` kernel per dense matmul — **~453 quantize
launches/token, 0.47 ms/token**, 26% of njn kernel time vs seppia's 8%.
Seppia quantizes each activation **once** into a q8 scratch (prologue kernel)
and every consumer GEMV reads the pre-quantized input, so the quantize class
scales with activations, not matmuls.

## Source (~/repo/seppia @ 661ae11)

| seppia file | what | port location |
|---|---|---|
| `src/kernels/dense/gemv_q8_quant.cu:19-35` | `quantize_x_q8_1_flat_kernel` (prologue) | `seppia_q8_gemv.cuh` — exact port |
| `src/kernels/dense/weight_tile_dp4a.cuh:105-137` | `quantize_f32_warp32` / `quantize_x32_warp` | exact port |
| `src/kernels/dense/gemv_dp4a.cu:92-161` | `gemv_dp4a_kernel` structure (warps-per-row, smem reduce) | ported |
| `src/kernels/dense/gemv_dp4a.cu:117-211` | `dot256_dp4a` q8_0 branch (dp4a inner loop) | ported |
| `src/kernels/common/convert.cuh:235-253` | `warp_reduce_sum` / `warp_reduce_max` | exact port |

## Semantics (verified line-for-line against the source)

- **Activation quant** (per 32-col block, one warp): `amax = max|x|`;
  `d = amax/127`; `q = clamp(round(x·127/amax), -127, 127)`; 8 int32 words
  per block, word `w` packs activations `4w..4w+3` (little-endian bytes,
  built with the `shfl_xor` 1/2 pattern from the source).
- **Weight quant** (CPU side here; seppia does it in the repack pass):
  `d = amax/127` stored **fp16**; `q = clamp(round(w/d), -127, 127)`.
- **GEMV**: lane `L` owns block `sb = L>>2` of each 256-col chunk and word
  pair `q = L&3` (activations `8q..8q+7` of that block); per (row, m, chunk):
  `acc += (d_w·d_x) · (dp4a(w0, a0) + dp4a(w1, a1))`; warp butterfly reduce;
  optional `WARPS_PER_ROW` split with the same smem cross-warp reduce as
  seppia's kernel.

## Deviations from seppia (deliberate)

1. **Weight layout**: natural row-major `[row][col]` int8 + separate
   `[row][col/32]` fp16 scale array, instead of seppia's repacked
   256-col chunk-interleaved layout (theirs feeds their shuffle-gather
   loader; the dp4a math is identical). A repack pass can be added later
   without touching the kernel math.
2. **Epilogue**: direct store. Seppia's templated fused epilogues
   (`gemv_silu.cu`, `gemv_swiglu.cu`, `gemv_gated_mix.cu`, `gemv_topk.cu`,
   `router.cu`) are follow-up ports; the store point is the hook.
3. **No PDL / L2-policy args**: PDL is inert on sm_89 for both engines
   (RESEARCH_REVIEW.md correction 3); L2 evict hints measured ≤1% and
   withdrawn.

## Files

- `seppia_q8_gemv.cuh` — ported kernels + host launchers
- `cpu_quant.hpp` — CPU mirrors of the quant/dequant math (test + bench)
- `test_dense_gemm.cu` — correctness gate (two references per shape:
  same-operand kernel check < 1e-5 rel-L2; quantization-error report < 5e-3)
- `bench_dense_gemm.cu` — decode-shape bandwidth bench (us/call, GB/s, %peak)
- `Makefile` — `make` (nvcc, sm_89)

## Reproduce

```bash
make                                    # builds both (nvcc, sm_89)
./test_dense_gemm --cpu-only           # quantizer/reference sanity, no GPU
./test_dense_gemm                      # GPU correctness gate (needs free GPU)
./bench_dense_gemm                     # decode shapes: (2048,512),(512,2048),(2048,2048) x M=1..8
```

Shapes mirror the model's dense-Q8_0 family (shared-expert gate/up and down,
per `kernels/moe/weights/meta.json`) plus a square case. Seed 3407 per repo
convention.

## Status log

- 2026-12-18: ported; compiles sm_89 (CUDA 13.5). CPU-only checks pass.
- 2026-12-18: **GPU verification done** (shared card, live server held VRAM;
  test needs <10 MB). Correctness gate PASS on all 5 shapes: kernel rel-L2
  2.9e-7 .. 8.2e-7 vs the same-operand reference (fp32 ordering noise),
  quantization error 5.1e-3 .. 5.8e-3 vs the 1e-2 synthetic gate. Two
  reduction bugs found and fixed during bring-up (warp reduce inside
  `if (lane==0)`; smem store of unreduced partial) — both were porting
  errors, not upstream semantics.
- 2026-12-18: bench (weight buffers rotated through >120 MB so the numbers
  stream from DRAM, not the 72 MB L2): 2048x512 M=1..8: 322-378 GB/s
  (32-38% peak); 512x2048 M=1..8: 254-349 GB/s; 2048x2048 M=1..8:
  595-653 GB/s (59-65% peak). Small-N shapes are latency-bound (few CTAs),
  as expected for decode GEMV; the fork's real decode overlaps many of these
  across layers via CUDA graphs.
- Next: (1) fused-epilogue ports (silu/swiglu/gated-mix/router);
  (2) integration path into the fork — candidate: replace the per-matmul
  `quantize_q8_1` in the Q8_0 MMVQ path with the prologue +
  pre-quantized-consumer scheme (fork file: `ggml/src/ggml-cuda/mmvq.cuh` /
  `mmvq.cu`, fusion hook in `fusion.cu`); (3) re-measure window-10 class
  split (quantize class should collapse).

## Expected impact (honest ceiling)

Per the fork-side fuse analysis (SEPIA_PORT_PLAN.md "Fusion ceiling"): the
fusable slice is ~13% of kernel time; this port removes the *separate
quantize launches* (0.47 ms/token) but the quantize work itself is inherent
(distinct activations). Realistic decode upside: low-single-digit percent
end-to-end until paired with the epilogue fusions and the concurrency work
already baked in (`GGML_CUDA_GRAPH_OPT=1`). The strategic value is the
consumer-scheme: it's the prerequisite for seppia-style epilogue fusion.