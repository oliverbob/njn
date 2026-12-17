# SEPIA_PORT_PLAN — parity by copying the implementation

> **REVIEWED 2026-12-17 (v2) — read `SEPIA_PORT_PLAN_REVIEW.md` before acting
> on this plan.** Headlines: (1) the pattern source is **`~/repo/seppia` =
> sfumato-ai/seppia @ 661ae11** (the real upstream); `~/repo/sophia` is a
> failed attempt (no shared git history) — this plan's "target sheet" came from
> sophia's dead-end Rust engine and its windows 9–11 "seppiaph" baselines were
> measured against sophia's build, so re-baseline against upstream before
> further kernel work; (2) QEngine dst entries are void (out of scope by
> directive) — target is the `qwen4-engine` llama fork; (3) upstream has evolved
> past everything measured here (Phase 4A/4B/4C roofline, MoE S8TC, spec_policy
> EVICT tree, cascaded DFlash2, GDN slots, fp8_a16) — several closed verdicts
> (MoE leave-as-is, spec-track-closed, no-s8tc) must be re-verified at
> re-baseline.

Goal (2026-12-17 directive): reach `~/repo/seppia` performance by copying its
implementation directly. **Seppia is our pattern** — our own reference
implementation; copying it into njn is the intended work.

Naming: `~/repo/seppia` is the notes dir (WHY-FAST.md + empty `build/sm89`
skeleton; no binary on disk anywhere). The one seppia implementation on this
machine is `~/repo/sophia` (github `oliverbob/sophia`, git `0b567b7`), which
builds the running `build/sm89/seppia` binary — that tree is the copy source.
Licenses (seppia BSL-1.1 / Sophia SBL-1.0) permit personal use; this repo's
local hub keeps artifacts local anyway.

## Assets

| asset | path | what it gives |
|---|---|---|
| seppia source | `~/repo/sophia/engine/` | Rust+CUDA engine: `engine-kernels/src/{kernels,gemv,moe,moe_q,gdn,qsa,route,route,embed,mem,hc,mtp}.cu`, `engine-gpu/src/{runner,spec,mtp,ple,ple_layer}.rs` |
| seppia docs | `~/repo/sophia/docs/`, `DESIGN.md`, `OWN-ENGINE.md` | architecture, perf engineering notes |
| seppia own profiles | `~/repo/sophia/engine/prof_eager.sqlite`, `prof_batch8.sqlite` (+ `.nsys-rep`) | **target kernel timings for free** |
| why-fast | `~/repo/seppia/WHY-FAST.md` | source-verified 6-lever decomposition |
| our engines | `engine/` (QEngine, C++/CUDA, has `dflash.cpp`, `disk_tier*`) and `qwen4-engine/` (llama.cpp fork + measurement harness) | port targets |

## Lever → port map (ordered by expected gain)

1. **Engine floor ~1.7x** — zero-alloc decode loop, CUDA graphs for everything,
   INT8 tensor-core dense path, L2 hints. (PDL inert on sm_89 — skip.)
   src: `engine-gpu/src/runner.rs`, `engine-kernels/src/{kernels,gemv}.cu`
   → dst: `engine/src/{engine.cpp,flash/}`; llama fork already has TC gate/up.
2. **Spec stack (~2x over plain)** — DFlash2 block-diffusion + suffix graft +
   AIMD window + confidence cutoff.
   src: `engine-gpu/src/{mtp,spec}.rs`, `engine-kernels/src/{mtp,route}.cu`
   → dst: `engine/src/dflash.cpp`; fork has mtp/d3 + aimd patches.
3. **seal2 KV (2.41-bit, FWHT+QJL)** — bandwidth + ctx headroom.
   src: `engine-kv/` → dst: QEngine KV; fork: unmeasured (GOAL lever 4).
4. **PLE 10.7 GiB pinned-host table** — src `engine-gpu/src/ple*.rs`
   → dst: replace plain mmap (`-ot per_layer_token_embd=CPU`) with pinned+prefetch.
5. **KV tiering (host hugepages + NVMe)** — src `engine-kv/` + runner parking;
   dst: QEngine already has `disk_tier*` skeleton to fill in.
6. **Serving discipline** (bounded FIFO, XGrammar, telemetry) — lowest priority
   for decode parity; port last.

## Method per port

- Read the sophia kernel, port semantics (not necessarily code shape) into
  QEngine; validate rel-L2 vs sophia output on the same inputs where possible,
  else vs llama.cpp reference (threshold 5e-3, see GOAL M1).
- Benchmark per kernel class on idle GPU (median of 10, `scripts/` patterns).
- Log every port + regression in `qwen4-engine/GOAL.md` table; commit; push to
  `origin` (~/localhub/njn).

## Target sheet — sophia `engine/prof_eager.sqlite` (eager capture, digested 2026-12-17)

| kernel | total ms | calls | avg us | role |
|---|---|---|---|---|
| gemm_iq4xs_kernel<8> | 1977.6 | 5680 | 348 | INT4 tensor-core GEMM (dominant) |
| repack_iq4xs_kernel | 1410.0 | 80 | 17625 | **one-time startup repack** |
| gemm_inout_q_kernel<8> | 757.3 | 6300 | 120 | in/out quantized GEMM |
| repack_q4k_kernel | 646.3 | 40 | 16159 | **one-time startup repack** |
| gemm_q4k_kernel<8> | 508.1 | 2840 | 179 | Q4_K TC GEMM |
| gemm_inout_q_kernel<13> | 473.8 | 1890 | 251 | attn-path GEMM (type 13) |
| grouped_moe_gemm_kernel<8> | 471.4 | 8520 | 55 | grouped MoE GEMM (decode unit) |
| hc_norm_down + hc_up_mix | 470.1 | 11502 | — | hyper-connection pair |
| gdn_recur_b_kernel | 200.9 | 1890 | 106 | GDN recurrence |
| qsa_select_b + qsa_attend_b | 241.8 | 1260 | — | QSA attention |
| moe_route_topk_b | 109.0 | 2520 | 43 | routing |
| gemv_inout_q_kernel<8> | 101.2 | 800 | 127 | decode GEMV |

Reads: (1) backbone = IQ4_XS TC GEMM + grouped MoE GEMM + in/out GEMM family —
our lever-2 port list, in priority order; (2) `repack_*` are startup-only
(80+40 calls), so steady-state decode pays no repack cost — consistent with
the head-repack A/B refutation (head variant stays dead; full-model repack is
their standard); (3) 55us grouped-MoE GEMM avg is the per-call target the
QEngine moe path must meet/beat.

## First-port read: `engine-kernels/src/moe_q.cu` (2026-12-17)

Seppia's MoE split is by regime, not one kernel:

- **Startup (once):** `repack_iq4xs_kernel` / `repack_q4k_kernel` rewrite the
  interleaved GGUF expert tensor into expert-contiguous form: unpacked 4-bit
  codes `codes[e*npos + p]` + an 8B (IQ4_XS) / 16B (Q4_K) per-position header
  (d, scales, min). This is the "exact repack (path A)" — bit-exact vs the f32
  oracle, so the fused GEMM inherits exactness.
- **Decode grouped GEMM (SIMT, NOT tensor cores):** `gemm_iq4xs_kernel` /
  `gemm_q4k_kernel`: grid = (task, 32-wide output tile), block = (32 lanes,
  ROW_WARPS=8) splitting the `dim_in` reduction, cross-warp smem reduce;
  dequant-on-the-fly fused into the dot product; bf16 in/out. The win over a
  naive grouped GEMM is parallelism (enough warps to hide memory latency) +
  coalesced code/header reads from the repacked layout — consistent with the
  decode physics (TC crossover ~T=64; seppia's own profile shows 55us avg per
  grouped call, TC only on the dense side: `gemm_iq4xs` 348us avg).

Port consequence: the llama-fork TC gate/up (2.03x @ T=2048) covers PREFILL;
for DECODE the thing to copy is seppia's repack + warp-parallel fused-dequant
grouped GEMM (our `moe_kernel.cuh` down path is still scalar). QEngine's dsv4
expert-tier machinery (`disk_tier*`, FP4 host copies) already owns the
repack-adjacent plumbing; the fused GEMM itself is the new piece.

## Window-10 classify results (njn1 vs seppiaph, ns per output token)

| class | njn1 | seppiaph | read |
|---|---|---|---|
| dense-q8 | 1,382,791 | — | our Q8_0 dense matvec |
| attn-q5k | 599,376 | — | Q5_K attn proj |
| q6k-head-hc | 793,887 | — | Q6_K output head |
| dense-tc | — | 3,641,679 | seppia int8-TC dense (we WIN the dense family: 2.38 vs 3.64) |
| moe (gateup+down+routing) | 1,022,384 | 895,279 | near parity; seppia repack+SIMT fused GEMM worth ~0.12 |
| attn-flash+gdn-ssm | 436,377 | 290,645 (attn-gdn) | seppia GDN/QSA recurrence 1.5x cheaper |
| **quantize-overhead + hyperconn-misc + gemm-fp** | **1,629,648** | **408,681 (other)** | **THE gap: 26% of our kernel time vs 8%** |
| TOTAL | 6,179,113 | 5,236,285 | kernel ratio 1.18x |

Reads:
1. Kernel-time ratio 1.18x vs wall ratio 1.47x -> ~25% of the wall gap is
   host-side (gaps/launch/serialization), not kernels. Follow-up: gap analysis.
2. Port priority 1: collapse our elementwise/norm/quant stack (1.63 ms/tok)
   into GEMM epilogues + graphs (seppia's "everything graphed, zero-alloc"
   lever-1). That alone closes most of the kernel gap.
3. Port priority 2: GDN/QSA recurrence shape (0.43 -> ~0.29 ms/tok).
4. Port priority 3: moe_q.cu repack+SIMT fused GEMM (small, ~0.12).
5. Do NOT port their dense TC path blindly — we are already faster there.

## Kernel-name map (window-10 dumps) + host_gap.py

host_gap.py: both GPUs ~100% busy (0% host idle) -> the gap is WORK SHAPE, not
launch stalls: **2125 kernels/token @2.9us avg (njn) vs 667 @7.8us (seppia)**.
Fusion (fewer, fatter kernels) is the lever; graphing alone won't help.

njn top: mul_mat_vec_q Q8_0 0.55ms/tok (923k calls), Q5_K 0.60, IQ4_XS 0.54,
Q4_K 0.29, Q6_K head 0.44+0.35, mul_mat_vec_f 0.33, **quantize_q8_1 0.47
(2.32M calls = 453/tok = KV q8_0 quantized as separate kernels; seppia fuses
its KV codec into attention)**, rms_norm/topk/gdn separate.

seppia top (names carry the design): s8tc_gemv_16r(_sk/_splitk_fused) int8-TC
GEMV, s8tc_silu_q8_fused, s8tc_swiglu_q8_fused, s8tc_gated_mix_m1,
router_softmax_256_fused, moe_up_q8_m1_fast, moe_down_q4k_m1_direct,
gdn recurrent conv+norm+gated, **head::pruned pass1 0.14ms/tok (vs our 0.44)**.

Port order: (1) fused activation/mix/router epilogues (kill the elementwise+
quant stack); (2) pruned head; (3) KV codec fused into attention (seal2-style);
(4) moe up/down direct kernels.

## fuse_bench.md — NEGATIVE result, redirect (2026-12-17)

kernels/fuse/fuse_bench.cu (nvcc sm_89): unfused 3-kernel elementwise+quant
chain vs single fused kernel at decode shapes M in {1,8,64,512} x I=768:
**0.92-1.02x — no win.** At decode sizes the chain is launch/latency-bound
(all ~7-11us), so fusing the elementwise ops saves nothing.

Cross-read with host_gap: our union-busy 32.1s == span (fully serialized, one
stream); seppia union 21.5s < sum 26.8s (overlaps streams). The 1.47x wall gap
is mostly **serialization + per-kernel count**, not kernel speed. Redirect:

1. Concurrency: run independent decode work (attention / MoE / norm chains) on
   parallel streams, or CUDA-graph the whole decode step so the GPU overlaps.
2. Faster GEMV (int8-TC s8tc-style) to cut the 667->? kernel durations.
3. Keep epilogue fusion only where it removes a FULL kernel (quant into GEMM),
   not the micro elementwise chain.

## Head + KV-quant findings (2026-12-17)

- **Pruned head is a MODEL-FORMAT change, not a kernel port.** seppia's
  `head/pruned_unembed` is a ternary/b1-xor quantized head (k_hidden=2304,
  pruned-vocab index planes). It presupposes a repacked+pruned head tensor we
  do not have. Dropped as a first port; revisit only with a head-repack pass.
- The 453/token `quantize_q8_1` (0.47 ms/tok) is the **KV q8_0 codec** in the
  flash-attn path (fattn-vec / quantize_q8_1_to_shared). seppia fuses its KV
  codec into attention; fusing ours removes a whole kernel class. Next port
  candidate (invasive: llama.cpp fattn KV-write path).

## Concurrency lever (2026-12-17)

The fork already has the overlap seppia shows: `GGML_CUDA_GRAPH_OPT=1`
(ggml-cuda.cu:3011) reorders independent nodes onto up to 8 streams
(`GGML_CUDA_MAX_STREAMS`), captured into the CUDA graph. It is OFF by default.
This is the concurrency the wall-vs-kernel gap implies; enabling it is the
direct test of the serialization hypothesis. `scripts/concurrency_ab.sh` A/Bs
tg tok/s off vs on (guarded on >=22000 MiB free; needs seppia + the 4 VRAM
holders stopped, recover-wrapped).

**Measured (2026-12-17, recover-wrapped A/B):** GGML_OPT on vs off =
decode **155.2 vs 141.5 t/s (+9.7%)**, prefill **263.6 vs 183.8 (+43%)**.
Confirms serialization; bake into serve defaults as a no-code lever.

**Window 11 (concurrency on):** njn2 128->142.1, floor 1.47x->1.39x. But the
per-class kernel mix is UNCHANGED (njn1 6.33M vs seppiaph 5.36M ns/tok):
concurrency hides launch gaps, not kernel work. The remaining kernel lever is
still the elementwise/quantize overhead stack (1.68M vs their 0.42M ns/tok),
which needs graph-level "quantize-once" fusion (invasive), not micro-fusion.
Live seppia dflash2 reads 411.5 on the agent suite (practical target > plain).

**Op histogram (GGML_CUDA_OP_HIST, in ignored llama.cpp checkout):** per decode
step = 5405 nodes: 515 MUL_MAT + 120 MUL_MAT_ID + 214 norm. The ~453/token
quantize_q8_1 are one per q8_0 dense matmul (activation re-quantized per matmul).
Correction: mmvq.cu:1772 quantizes each matmul's activation once (not a wasted
re-quantize) - ~453 matmuls/tok => ~453 quantizes, inherent to a
quantized-activation GEMV. seppia's edge is its s8tc TC GEMV fusing quantize + int8 TC dots.

**s8tc evaluation (window-11 classes):** seppiaph dense-tc = 3.72M ns/tok vs our
dense family (q8 1.42 + q5k 0.63 + head 0.80) = 2.85M ns/tok. seppia spends MORE
on dense at decode. At M=1 a GEMV is memory-bound; int8-TC MMA wastes the TC
(tiny M) + adds quant overhead. s8tc wins at large M (prefill/batch), NOT decode.
=> Porting s8tc for decode would REGRESS. Do not. The decode lever remains
kernel-count/epilogue fusion (partly captured by concurrency), not the GEMV.

**Fusion ceiling (b):** mmvq.cu:1765 already reuses a producer-written q8_1; the
453 quantize are DISTINCT activations (no reuse), so quantize is inherent.
Fusable slice = norm/scale/elementwise (~0.8M of 1.68M ns/tok) ~= 13% kernel
time. The dominant serialization lever was concurrency (done). Remaining upside
from further fusion is modest (~13%); not worth a large rewrite unless paired
with more concurrency.

## Consolidated read (2026-12-17)

Per-class the stack is near parity or we win; the 1.47x wall gap is mostly
serialization (deferred) plus two kernel-level items:

1. **Dense q8_0 activation quantize** (the separate `quantize_q8_1`, 0.47
   ms/tok): KV q8_0 is already fused in fattn; these are the activation
   quantizes feeding dense q8_0 matmuls. seppia avoids them with an int8-TC
   GEMV that takes fp activations (s8tc). Port = give dense layers a fused
   fp-activation int8 GEMV (copy s8tc semantics), removing the separate
   quantize kernels. This is the largest remaining kernel-level win.
2. MoE gate/up AND down already have TC paths; near parity; leave as-is.
3. Pruned head = format change (dropped). GDN near parity. Router near parity.

So the next concrete kernel port is the dense fused-fp-activation int8 GEMV.

## Immediate next steps

- [x] Rerun `scripts/engine_floor_window.sh` (C2 fixed) — window 10 complete,
      floor measured 1.47x, both traces captured.
- [x] Digest sophia `prof_eager.sqlite` target sheet + `moe_q.cu` read.
- [x] Classify njn1 vs seppiaph traces (regex fixed for `mul_mat_vec_q`).
- [ ] Port priority 1: fuse elementwise/norm/quant into GEMM epilogues +
      graph the decode loop (QEngine), target 1.63 -> ~0.6 ms/tok.
- [ ] Host-side gap analysis (wall 1.47x vs kernel 1.18x): per-kernel launch
      gaps on the njn trace vs seppiaph.
- [ ] Port priority 2: GDN/QSA recurrence; 3: moe_q repack+SIMT fused GEMM.