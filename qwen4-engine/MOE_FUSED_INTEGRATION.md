# Fused MoE integration spec (kernel-track milestone 4)

Status: SPEC (2026-12-17). Predecessor: kernels/moe/KERNEL.md milestones 1-3
(tc_probe 123 TF/s, iq4_gemm pipe2 52.8 TF/s, TC gate/up + TC down in
moe_kernel.cuh, correctness ALL PASS, bench: tc-all 5.49x @ T=2048, 4.08x @
T=512, 1.21x @ T=1 - TC wins at every measured T).

Goal: make the serving stack actually use those kernels. Today the fused MoE
op is standalone; llama.cpp still runs mul_mat_id (gate) + mul_mat_id (up) +
swiglu + mul_mat_id (down) + weighted-reduce per MoE layer. This spec wires
the fused path into the fork behind an opt-in flag, with a validation ladder
that gates every step.

## 1. Current path (verified map of the fork @ d525f61)

Model arch is `qwen4exp` (NOT qwen3moe): 40 trunk layers + 1 MTP, n_embd
2048, 256 experts / 8 active, expert FFN 512, shared expert 512 (Q8_0).
Per-layer MoE subgraph (src/llama-graph.cpp `build_moe_ffn` :2431-2851,
called from src/models/qwen4exp.cpp:1517-1528):

| step | op | shape |
|---|---|---|
| router | build_lora_mm(gate_inp) | W [2048,256] f32 -> logits [256,T] |
| gating | ggml_soft_max | [256,T] |
| top-k | ggml_argsort_top_k | ids [8,T] i32 |
| w gather | ggml_get_rows(probs, ids) | [1,8,T] |
| w norm | sum_rows + clamp(6.1e-5) + div | [1,8,T] (== our MOE_WNORM_EPS) |
| experts up | mul_mat_id(up_exps) | [512,8,T] |
| experts gate | mul_mat_id(gate_exps) | [512,8,T] |
| swiglu | ggml_swiglu_split | [512,8,T] |
| experts down | mul_mat_id(down_exps) | [2048,8,T] |
| reduce | mul(weights) + per-slot view + add chain | [2048,T] |
| shared exp | separate subgraph (qwen4exp.cpp:1532-1556), ggml_add | [2048,T] |

CUDA mul_mat_id dispatch (ggml/src/ggml-cuda/mm.cu:560-759): MMVQ (T<=8),
MMQ-few (2..24 rows), MMQ (large T), host-sync fallback (breaks graph
capture). The fork ALSO has runtime pattern-fusions (ggml-cuda/fusion.cu):
topk_moe (softmax..weight-norm -> 1 kernel), shared-expert MMVQ fusion,
moe_weighted_reduction, gate/up/GLU MMQ fusion.

## 2. Weight layout: our kernel reads ggml tensors directly

Confirmed against ggml layout rules (ggml.c:3498-3577) and the extraction in
kernels/moe (KERNEL.md:73-86):

- gate/up: [2048, 512, 256] IQ4_XS. Row (out-dim) = 8 blocks x 136 B =
  1088 B contiguous; expert stride 512*1088 = 557,056 B. Byte address of
  (expert e, out o, col c) = (e*512 + o)*1088 + block(c) offsets == our
  kernel's indexing exactly.
- down: [512, 2048, 256] Q4_K. Row = 2 blocks x 144 B = 288 B; expert
  stride 2048*288 = 589,824 B == (e*2048 + o)*288 in moe_kernel.cuh.
- Activation/output orientation: a ggml [2048, T] f32 tensor with
  nb = {4, 8192} is byte-identical to C row-major moe[T][2048]. Our
  kernels' X[t*2048+k] and scatter moe[t*2048+o] write straight into ggml
  tensors - NO transpose anywhere. ids [8,T] == row-major [T][8] likewise.

=> The ggml op can pass tensor data pointers + nb strides straight to the
ported kernels. Assert expected strides at op-init (fail loudly on layout
drift).

## 3. Design: new graph-level op (chosen) vs fusion.cu pattern (rejected)

Chosen: GGML_OP_FFN_MOE - a real graph op replacing the expert chain
(up-mmid, gate-mmid, swiglu, down-mmid, mul, add-chain) with one node.
Precedent: GGML_OP_DSV4_HC_PRE (ggml.h:417, ggml.c:6770-6822,
ggml-cuda.cu:2277 dispatch + :4061 supports_op, kernel dsv4-hc.cu).

Rejected: fusion.cu runtime pattern rewrite. Reasons: the chain is 6+ nodes
with MoE-cache src[3]/src[4] variants; pattern matching per graph replay adds
failure modes; a graph op is explicit, unit-testable, and follows the fork's
own recent recipe.

### 3.1 Op signature

    ggml_tensor *ggml_ffn_moe(
        ggml_context *ctx,
        ggml_tensor *cur,      // [2048, T]   f32  (input, post HC-mix)
        ggml_tensor *ids,      // [8, T]      i32  (argsort_top_k result)
        ggml_tensor *weights,  // [1, 8, T]   f32  (normalized expert weights)
        ggml_tensor *gate,     // [2048,512,256] IQ4_XS
        ggml_tensor *up,       // [2048,512,256] IQ4_XS
        ggml_tensor *down);    // [512,2048,256] Q4_K
    // -> [2048, T] f32 (replaces experts*weights + add chain)

Routing (router matmul, softmax, top-k, weight norm) STAYS OUTSIDE the op:
it is already fused by topk_moe, it feeds the MoE-cache/benchmark hooks
(build_inp_moe_ids), and keeping it out shrinks the op's surface. Shared
expert stays outside too (existing separate subgraph + ggml_add).

### 3.2 Emission

In build_moe_ffn (llama-graph.cpp:2634-2846): when
  (a) cparams flag `ffn_moe_fused` is set (v1: env LLAMA_FFN_MOE=1 only),
  (b) no MoE cache is attached to the model (device-resident experts only),
  (c) n_expert_used == 8 and dims match (2048/512/256),
emit the single op instead of the 6-node chain. Otherwise the existing chain
is untouched (zero-risk default-off).

### 3.3 CUDA execution (ggml-cuda/moe-fused.cu, auto-globbed by CMake)

Port of kernels/moe/moe_kernel.cuh with these changes:
1. No router (ids/weights come from the graph); add a small `bucketize`
   kernel: ids [8,T] -> cnt[256] + bucket (atomicAdd fill, same as the
   standalone router's tail).
2. Bucket stride becomes a parameter (standalone hardcodes MOE_MAXT=2048;
   here stride = T*8, worst-case per-expert bound; bucket workspace =
   256*T*8 i32 = 8 MB at T=1024, pool-allocated per exec - capture-safe
   via the ggml-cuda pool like every other scratch alloc).
3. gateup/down TC + scalar kernels keep their tc_min dispatch contract;
   tc_min default 1 (bench: TC wins at every T), env knob
   LLAMA_MOE_TC_MIN for A/B.
4. Down epilogue atomicAdds weighted contributions straight into the ggml
   dst tensor ([2048,T] == row-major [T][2048]); dst is zeroed first
   (cudaMemsetAsync - capture-safe).
5. Weight pointers/strides read from tensor nb[] with asserts (no hardcoded
   1088/288 without verification).
6. n_expert_used hardcoded 8 for v1 (packed = t*8 + slot); assert.

supports_op (ggml-cuda.cu:3547 region): cur f32, dst f32, ids i32, weights
f32, gate/up IQ4_XS, down Q4_K, all device-resident; else unsupported.

### 3.4 Constraints (v1, documented)

- CUDA backend only; no MoE cache (-cmoe / --moe-cache-mib with host
  experts); full-offload configs only (the champion config's cache is
  "largely inert" under -ngl 999 per RESULTS.md:90-91, so this costs us
  nothing today).
- f32 dst (matches current BF16-fallback precision policy; bf16 dst later).
- No host syncs anywhere in the op -> stays CUDA-graph-capture compatible
  (the current fallback path is NOT; that is part of the win).

## 4. Validation ladder (gate each step)

V1 unit: standalone test_moe unchanged (regression guard for the ported
   kernels; rel-L2 < 5e-3 matrix must stay ALL PASS).
V2 equivalence: fixed prompt set, greedy decode with flag on/off; token
   sequences must match for >= 200 tokens (block-level rel-L2 3e-4 predicts
   near-identical greedy paths; divergence => precision investigation before
   proceeding).
V3 loss: perplexity on a fixed text sample, on/off within 0.5%.
V4 suite: 20-prompt agent suite (prompts/agent_prompts.txt) quality smoke.
V5 throughput (the acceptance gate for GOAL.md M2/M3):
   - llama-bench pp512/tg: expect the 4-5.5x block win to show at pp;
   - tune_window-style A/B (champion config + LLAMA_FFN_MOE=1), position-
     matched adjacent pairs per the window-7 hazard note; 256 and 512 gen;
   - decode-only regression check (tg256): fused op must not LOSE vs the
     MMVQ path at T=1..8 (standalone said 1.1-1.2x vs our scalar; llama.cpp
     MMVQ is the real baseline - if it loses, add per-T dispatch: fused op
     for T >= threshold, existing chain below it).

## 5. Implementation order

1. moe-fused.cu/.cuh: port bucketize + gateup (scalar+TC) + down (scalar+TC)
   from kernels/moe/moe_kernel.cuh; stride-parameterized; compile via cmake.
2. ggml.h enum GGML_OP_FFN_MOE + ggml.c creator (+ ggml.c meta/op-isnn).
3. build_moe_ffn emission behind LLAMA_FFN_MOE (llama-graph.cpp).
4. ggml-cuda.cu: supports_op + compute_forward case.
5. V1/V2 harnesses; then V3-V5 windows.

Estimated: steps 1-4 = one focused implementation session; V5 needs a
measurement window (seppia-stop protocol, kbench_window.sh pattern).

## 6. Risks

- Precision: fp16 activations/weights in the TC path (rel-L2 ~3e-4 block
  level). Mitigations: V2/V3 gates; scalar path kept in-tree; LLAMA_MOE_TC_MIN
  knob.
- Decode regression: MMVQ at T<=8 is well-tuned; our standalone comparison
  was against OUR scalar kernel, not MMVQ. V5 tg-check decides; per-T
  dispatch is the fallback.
- Graph capture: workspace allocs must go through the backend pool (as all
  ggml-cuda scratch does); no cudaMalloc/cudaMemcpy-sync in the op.
- MoE-cache interplay: excluded in v1 by construction (constraint 3.4).
- MTP draft layers: if the draft has MoE layers they get the op too via the
  same builder - precision gates (V2/V3) cover it.
- Fork hygiene: integration touches llama-graph.cpp/ggml.{h,c}/ggml-cuda.cu
  + new files; the 4 uncommitted bake-in files stay untouched; no commits
  without asking.
## Implementation status (2026-12-17, step 1-4 code complete)

Files touched in the fork (all uncommitted, on top of the bake-in changes):
- NEW ggml/src/ggml-cuda/moe-fused.cuh + moe-fused.cu: port of
  kernels/moe/moe_kernel.cuh (bucketize is new; router dropped - ids/weights
  come from the graph). bucketize is stride-aware (argsort_top_k returns a
  strided view, nb[1] = 4*n_expert, not contiguous). half_to_float replaced by
  __half2float (moe_h2f); kIQ4NL int table by the float mirror; get_scale_min_k4
  vendored as moe_get_scale_min_k4. PDL lc/sync hooks added (no-ops on sm_89).
- ggml/include/ggml.h: GGML_OP_FFN_MOE enum (after TOP_K_MASK) + ggml_ffn_moe decl.
- ggml/src/ggml.c: op name/symbol table entries, GGML_OP_COUNT 101 -> 102 (x2),
  ggml_ffn_moe creator (6 srcs, op_params[0] = tc_min).
- ggml/src/ggml-backend-meta.cpp: GGML_OP_FFN_MOE added to the DSV4_HC/TOP_K_MASK
  handle_generic(scalar_only=true) group.
- ggml/src/ggml-cuda/ggml-cuda.cu: include, compute_forward dispatch case,
  supports_op case (type + shape gate).
- src/llama-graph.cpp: build_moe_ffn emits GGML_OP_FFN_MOE after the reshape when
  LLAMA_FFN_MOE=1 and all fallback conditions are excluded (no biases, no moe cache,
  no post_exp_norm, SILU, 256/8 experts, 2048/512 dims, swiglu_clamp off,
  IQ4_XS/IQ4_XS/Q4_K, contiguous weights). LLAMA_MOE_TC_MIN sets tc_min (default 1).

Build: ninja llama-server (in progress). Next: V1 standalone regression unchanged,
then V2 greedy on/off token match, V3 perplexity, V5 throughput window.
