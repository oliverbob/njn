# Research review - 2026-12-17

Audit of the performance claims in RESULTS.md, GOAL.md, and
~/repo/seppia/WHY-FAST.md before committing to a work phase. Method: re-read
all three docs end to end; re-verify every load-bearing claim against code
(ggml type enum, mma.cuh, PDL gating in both engines), the seppia README
benchmark tables, and raw window logs. No new measurements here; every
correction cites where its evidence lives.

## Verdict table

| # | claim (where made) | status | evidence |
|---|---|---|---|
| 1 | "spec gap: seppia 2.31x vs njn 1.50x" (WHY-FAST 3; reused as the spec-pivot rationale) | CORRECTED: cross-suite mix | 2.31x = 588.2/254.1 = seppia short+code domain (README). 1.50x = njn llama-bench. Same-suite numbers below |
| 2 | "dense layers are already int8, so seppia's requantize is a no-op / not a lever" (checkpoint analysis) | WITHDRAWN: enum misread | attn_qkv_gate is ggml type 13 = Q5_K, not 15 = Q8_K. Q8_K appears nowhere in the model. Dense path is mixed Q5_K/Q6_K/Q8_0/F32/BF16 |
| 3 | "PDL is part of seppia's engine floor" (WHY-FAST TL;DR + 2) | CORRECTED: inert on sm_89 | seppia pdl.cuh gates every PDL path on `__CUDA_ARCH__ >= 900`; fork gates GGML_CUDA_USE_PDL on GGML_CUDA_CC_HOPPER. 4090 = sm_89: compiled out for BOTH engines |
| 4 | "fork MMQ is int8 tensor-core" | VERIFIED | mma.cuh m16n8k32 s8 mma, gated `__CUDA_ARCH__ >= AMPERE` -> live on sm_89; quantize_mmq_q8_1 visible in nsys (3.2% + 0.5% of decode) |
| 5 | DFlash2 acceptance 0.322 | VERIFIED | 87/270 = 0.3222; RESULTS.md, logs/dflash2_verbose.log |
| 5 | fork DFlash2 drafter weights == seppia's | VERIFIED | scripts/verify_drafter_provenance.py 2026-12-17: all 81 tensors match, norms bit-exact, Q8_0 rel-L2 <= 0.0068 |
| 6 | champion ~229 tok/s, dedicated | VERIFIED | windows 5/7/8: 229.4 / 229.9 / 229.6; plain floor 143.9 (window 7) |
| 7 | fused-MoE track closed | VERIFIED as measured | decode 0.33-0.65x native, prefill 0.60x (V5, decode A/B, profile); KERNEL.md, MOE_FUSED_INTEGRATION.md |
| 8 | seppia 4090 published 254.1 / 488.9 / 588.2 | VERIFIED | ~/repo/sophia/README.md tables (int8 KV rows); agent domain 245.4 plain / 523.8 DFlash2 |
| 9 | DFlash2 n-max sweep: n=4 best, larger worse | VERIFIED | logs/tune_window.20261217-145432.summary: n=4 median 168.8; n=6..12 medians 144-149 |

## Correction 1: the spec gap was overstated by mixing suites

"2.31x vs 1.50x" compares seppia's DFlash2/plain on the llm-serving-bench
short+code domain (588.2/254.1) against njn's MTP d3/plain on llama-bench
(227.6/151.8). Different harnesses, different traffic. Same-suite numbers
(agent suite, dedicated windows 5-8):

| quantity | value | source |
|---|---|---|
| njn plain floor | 143.9 | window 7 |
| njn champion | 229.4-229.9 | windows 5/7/8 |
| njn spec multiplier | 1.59x | 229.4/143.9 |
| seppia agent-suite decode | 464.6-469.1 | windows 5/6/8 |
| seppia plain, published 4090 band | 245.4-256.7 | README (all domains except 224K) |
| seppia spec multiplier (derived) | 1.81-1.91x | 464.6-469.1 / plain band |
| engine floor (derived) | 1.70-1.78x | plain band / 143.9 |
| spec-gap factor (derived) | 1.14-1.20x | 1.81-1.91 / 1.59 |
| total gap (measured) | 2.03x | 466/229.4 |

Check: 1.70-1.78 x 1.14-1.20 brackets 2.03. Engine log-share 75-81% - this
reproduces window 7's independent "75-80% engine / 20-25% spec"
decomposition, which used the same anchors.

Sensitivity: if the agent suite's context lengths drag seppia plain toward
the 224K anchor (205.9), the split moves to ~1.43x engine / ~1.42x spec
(~50/50). Engine >= spec under EVERY published anchor; the spec lever cannot
be the dominant term.

Consequences:

- Spec-parity upside on the measured suite is ~+14-20% central (229 ->
  ~260-275; up to ~325 only under the worst-case plain anchor), NOT +53%
  (229 -> ~350). The "229 -> 350" projection mixed suites; withdrawn.
- Window 8's "spec track CLOSED - remaining gap is engine floor" stands.
  The later pivot to "spec multiplier = highest-EV lever" contradicted the
  repo's own decomposition and the window 6-8 evidence: graft = noise under
  position matching (window 7: +0.8-1.0%), AIMD = regression (139.9 vs
  167.4), n-max sweep best 168.8 < champion 229 (logs/
  tune_window.20261217-145432.summary).
- WHY-FAST section 3 repeats the cross-suite comparison. Its qualitative
  point (seppia's spec stack is deeper) stands; the size does not.

## Correction 2: dense layers are not int8

Full type census (both GGUF shards; enum from ggml/include/ggml.h):

| scope | types |
|---|---|
| all (911 tensors) | F32 335, Q8_0 302, Q6_K 81, IQ4_XS 80, Q5_K 48, Q4_K 40, BF16 24, F16 1, IQ4_NL 1 |
| non-expert | F32 335, Q8_0 302, Q6_K 81, Q5_K 45, BF16 24, F16 1, IQ4_NL 1 |
| expert | IQ4_XS 80, Q4_K 40, Q5_K 3 |

- attn_qkv_gate = Q5_K (type 13). The earlier "attention is Q8_K" read the
  enum wrong: Q8_K = 15, and type 15 does not appear in this model at all.
- hc_attn_up / hc_ffn_up = Q6_K; shared experts + hc_*_down_inject = Q8_0;
  norms/gates/ssm_a = F32; PLE table (ple_key/ple_value) and some q/k_proj =
  BF16; blk.1.ple_conv1d = F16.
- So the dense path is mixed 5/6/8-bit + F32/BF16, not int8. seppia's
  load-time "requantize dense to INT8" (WHY-FAST 2) is a real conversion,
  not a no-op. Whether the s8tc int8-TC path beats the native Q5_K/Q6_K MMQ
  path on sm_89 is UNMEASURED. The earlier "not a lever" verdict was based
  on the misread and is withdrawn; corrected status: open question, measure
  before investing. Expected magnitude at best single-digit percent
  (quantize_mmq_q8_1 is 3.7% of decode GPU time), not a multiplier.

## Correction 3: PDL is inert on sm_89 for both engines

- fork: ggml/src/ggml-cuda/common.cuh gates the PDL paths on
  `__CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER` (900).
- seppia: src/kernels/common/pdl.cuh gates every pdl_trigger /
  pdl_launch_dependents / grid-dependency path on `__CUDA_ARCH__ >= 900`.
- 4090 = sm_89 -> both compile PDL out. Remove PDL from the 4090
  engine-floor list. The remaining floor mechanisms (zero-alloc loop, graphs
  everywhere, int8-TC dense [see Correction 2 status], dedicated MoE GGUF
  kernels, L2 evict-first, fused GDN/QSA attention) stand.

## New calibration anchor (not previously used)

seppia README competitor table: Strata 0.1.75.1 (third-party engine) on the
same RTX 4090, same harness: Native MTP short+code 313.6 vs seppia MTP
488.9 and DFlash2 588.2. ~314 tok/s on that harness is already achieved
without being seppia; the hardware is not the limit, the engine stack is.
njn has never run the llm-serving-bench harness, so no direct njn number
exists there. Also: seppia 224K decode 547.1 vs Strata 233.4 - the
long-context edge is KV tiering + seal2, a separate axis from decode parity.

## Corrected lever map (what is actually left)

Gap decomposition (agent suite, measured): 2.03x total = ~1.7x engine floor
x ~1.15-1.2x spec.

1. Engine floor (~75% of gap; ~50% even in the worst anchor case) - the
   only track that can reach seppia:
   - L2 evict-first on decode KV streaming: WITHDRAWN 2026-12-17 by probe
     (scripts/fattn_probe.sh, logs/fattn_probe.20261217-152614): the
     KV-streaming kernels (flash_attn vec + mma) are 3.6% of total GPU time
     in the champion config; even a 30% kernel win is ~1% end-to-end, below
     the ~1% position-matched noise floor. The largest attention-family
     kernel is gdn_single (4.7%) - recurrent-state updates, not KV
     streaming, so the hint does not apply to it.
   - Dense int8-TC question (Correction 2): measure s8tc-style repack vs
     native Q5_K/Q6_K MMQ before investing.
   - Zero-alloc/graph discipline audit: fork already uses CUDA graphs;
     quantify remaining per-round overhead before building anything.
   - Dedicated MoE GGUF kernels: fused-MoE op already lost at decode
     (0.33-0.65x native); do not reopen without new evidence.
   - PDL: dead on sm_89 for both. Do not spend time here.
2. Spec (~25% central, ceiling ~260-275 on the measured suite):
   graft/AIMD/confidence ports measured as noise or regression (windows 3-8);
   drafter weights proven identical to seppia's; acceptance 0.322 is the
   measured reality of this harness. CLOSED per window 8 unless new evidence.
3. Separate axes (not decode tok/s): TTFT 37-47 ms vs ~100 ms (prefix reuse
   / embed-host); quality eval + IQ3_XXS comparison still blocked.

Bottom line: full parity (~466 agent-suite, ~588 short+code) = the engine
floor: multi-week, no bounded single lever. The honest bounded items are L2
evict-first plus the dense-int8 measurement; everything else on the critical
path is the open-ended kernel/engine program.

## Standing measurement constraints (from windows 5-8)

- position gradient: +23% decode from position 1 -> 6 within a window;
  within-window A/Bs must be position-matched or adjacent-paired.
- cross-window spread: +-11% on identical configs.
- any claimed effect needs a reversal test (window 6 -> 7: graft +13.5%
  became +0.8-1.0% = noise under position matching).
- dedicated windows need the VRAM gate (ginto-recovery.timer and friends
  held VRAM mid-window in windows 3-4).

## Open items

1. seppia plain on our agent suite (no-drafter run) would settle the
   engine/spec split without the published-anchor assumption. One window.
2. dense int8-TC vs native Q5_K/Q6_K MMQ on sm_89: profile + physics say
   NEGATIVE for decode (repack adds 40-70% bytes to bandwidth-bound GEMV;
   the Q5_K attn path is only 6.6% of decode). Closed unless prefill
   becomes the target (prefill is compute-bound, where repack could win).
2. NEW (2026-12-17 fattn_probe): output projection = ~17% of decode GPU
   time (output.weight Q6_K ~413 MB at 92% of peak bandwidth per call;
   3 draft GEMVs + 1 verify GEMM per MTP round = 1.86 ms). Kernel is
   already bandwidth-optimal; the levers are bytes (repack = quality
   risk, needs a quality gate) or draft-side-only projection (output-
   neutral by construction because the target verifies, but needs a
   separate low-precision head copy + draft-graph routing). See GOAL.md.
   UPDATE (2026-12-17 15:44 ABBA window): the Q4_K repack FAILED the quality
   gate - degenerate generation, MTP acceptance -> 0.00000, -57.7% decode
   (RESULTS.md). Bytes lever closed; draft-side-only variant remains, ~3-4%
   ceiling, low EV.
3. quality eval / IQ3_XXS comparison (RESULTS.md: still blocked).
4. TTFT/prefix-reuse axis (measured real; scope decision needed).