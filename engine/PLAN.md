# NJN Engine Program — reaching seppia-class performance on our own stack

**Created:** 2026-12-25 · **Status:** active · **Owner directive:** "ensure I achieve
[seppia-class performance] … with all the research of the www."

## 0. Goal (restated, binding)

njn's OWN stack reaches seppia-class decode throughput on this box (RTX 4090,
Qwen4-35B-A3B UD-IQ4_XS + DFlash2). Running seppia on :8003 is the STOPGAP, not
the achievement. Success = GOAL.md's definition: position-matched A/B (temp 0,
same-day window) vs the seppia reference config, decode tok/s + TTFT first, then
context/VRAM envelope. Reference numbers to beat (this box, seppia v0.7-0.8):
557 short+code / 831 math / 1032 code / 804 live-demo / 411.5 agent-suite.
njn best today: **227.6** (MTP d3, llama.cpp fork). Plain decode: 151.8.

## 1. Gap decomposition (measured, repo evidence — do not re-litigate)

From `qwen4-engine/RESEARCH_FINDINGS.md`, `PORT_PLAN.md` window-10/11, GOAL.md:

| slice | size | evidence |
|---|---|---|
| host/serialization | ~1.25x (wall 1.47x vs kernel-time 1.18x) | host_gap.py: 0% host idle; GGML_CUDA_GRAPH_OPT A/B: +9.7% decode, +43% prefill; window-11: floor 1.47→1.39 |
| kernel-work / engine floor | elementwise+quant stack 1.68M vs 0.42M ns/tok | 453 quantize_q8_1/tok (0.47ms), 77 HC Q6_K GEMVs (0.34ms), fp stragglers (0.35ms); "graphing alone won't help" |
| spec multiplier | ~1.5x vs ~2.5-4x | RESEARCH_FINDINGS §4: "ceiling was policy, not weights" |
| bandwidth/format | 1.6 vs ~1.15 GB/tok reads | UD-IQ4_XS + q8 KV vs seppia repack + seal2-class KV |
| head | 0.44 vs 0.14 ms/tok | pruned head = MODEL-FORMAT change (repacked ternary/b1-xor tensors don't exist yet) |

Roofline (local `engines/seppia/docs/ceilings.md`, measured on 4090-class silicon):
read-only streaming **959.6 GB/s**; L2 5.04 TB/s ≤64 MiB working sets, 2.3x cliff
beyond 72 MiB. → 1.15 GB/tok ⇒ ~834 tok/s ceiling; 1.35 GB/tok ⇒ ~711. The
750-850 target requires **≤~1.28 GB/tok** — scale-format budget is load-bearing.

## 2. Research findings (2026-12-25, www + local trees)

### 2.1 seppia's design is fully documented — locally
`engines/seppia/DESIGN.md` (+ docs/{MODULES,PERF_ENGINEERING,DEVELOPMENT}.md,
docs/sealkv.md, docs/ceilings.md) document the reference architecture:
zero-alloc decode loop; width-1 cuda graph double-buffered in mapped host mem;
spec widths {2,4,8} graphs; CUDA 12.8 conditional SWITCH verify/accept graphs;
drafter `proposal_buffers()` at fixed addresses; ONE host sync per round;
KV tiering with parked/extend/checkpoint reuse; per-expert GPU LRU slot cache;
PLE n-gram table host-mmap (0 GiB VRAM); blk.40 MTP; DFlash2 drafter module.
This is the blueprint for `engine/` (lane B) — architecture guidance, no src
translation (OWN-ENGINE.md charter; BSL-1.1 personal use; keep njn pushes
license-clean per PORT_PLAN local-hub convention).

### 2.2 DFlash 2 is fully public — the biggest multiplier is implementable
Inco AI blog (2026-08-18) + arXiv 2602.06036 (DFlash v1) + Arbora (arXiv
2611.38735). Mechanism:
- block-diffusion drafter: whole block in one pass, keep **top-16 candidates
  per position** (Recall@1 85.4%→Recall@16 99.5% at pos 0; oracle accept len
  6.79 vs top-1 4.27);
- **path selector**: low-rank bilinear adjacent-pair scoring, 256-d emb A(a),
  B(b) + context gate H(h_t); +2.0M params, +0.6% cycle latency; accept len
  4.27→4.61 (T=0), beats DSpark correction with 40x fewer params;
- **suffix-decay fix**: two-tap dynamic depthwise conv around each sublayer;
  +16.5M params (3%), +0.7% latency; last-position recall 72.9→77.6%;
- DFlash2 mean accept 5.97 vs MTP 4.54 (Qwen3.5-4B suite); SGLang serves
  2.7-3.4x AR throughput at bs=1.
**llama.cpp upstream already ships `--spec-type draft-dflash`** (and vLLM,
SGLang, Ollama do). Local drafter weights exist: `models/DFlash2/` (safetensors)
+ `models/DFlash2-qwen4.gguf` (arch `dflash`). OPEN QUESTION: does upstream
draft-dflash accept the qwen4 dflash GGUF, or only Inco's published drafters?
→ research item R1.

### 2.3 llama.cpp upstream moved past the fork on exactly the missing fusion
njn fork = `9e70cce7a` (2026-12-18, adds GGML_OP_FFN_MOE fused expert chain,
opt-in LLAMA_FFN_MOE=1 — measurement status unknown → R2). Upstream merged:
- **#34307 (b13633, 2026-12-22): CUDA group MMVQ mat-vecs sharing src1** —
  MUL_MATs reading the same src1 run as ONE group: one launch per weight type,
  src1 quantized to q8_1 ONCE. This is the producer-side "quantize-once"
  fusion RESEARCH_FINDINGS §5 asked for, now upstream. Fork predates it.
- #33019: split gate/up weight reads in small-k MMVQ (+5-20% decode).
- #34122: q8_1 rows via ggml_cuda_convert_lookup (prereq for #34307).
→ research item R3: cherry-pick #34122+#34307+#33019 into the fork, re-measure.

### 2.4 Cautionary data points (do not repeat)
- fused-MMVQ v1 (per-CTA smem quantize prologue): bit-exact but 20-25% SLOWER
  — producer-side fusion only (RESEARCH_FINDINGS postscript).
- convert-scratch: measured neutral e2e.
- Q4_K head repack: quality regression.
- s8tc INT8-TC at M=1: seppia spends MORE than us on dense (3.72 vs 2.85M
  ns/tok) — TC wins at large M only; do not port blindly.
- Pascal-era CUDA fusion regression (issue #32229): fusion must be A/B'd, not
  assumed.

## 3. Strategy: two lanes, one decision gate

### Lane A — fork fast wins (days, measurable this week)
1. R3: cherry-pick #34122 + #34307 + #33019 → position-matched A/B vs current
   fork (same prompt window, temp 0). Expected: kills part of the 453-quantize
   tax via grouping; every quantize removed from a hot path is ~1µs of launch +
   the kernel's work.
2. Bake `GGML_CUDA_GRAPH_OPT=1` (+ MAX_STREAMS) into serve defaults (measured
   +9.7% decode already; PORT_PLAN says "no-code lever").
3. R2: measure LLAMA_FFN_MOE fused expert chain (already in fork, unmeasured?).
4. R1: upstream draft-dflash + local DFlash2-qwen4 weights → if compatible,
   the spec-multiplier slice jumps without writing a drafter. If not: port the
   DFlash2 path-selection policy (selector + conv) per §2.2 — public spec.
5. Keep the oracle sacred: qwen4-engine bit-exact checks (temp 0, seed 3407)
   gate every merge.

### Lane B — standalone `engine/` (the pasted M2/M3 plan; weeks; durable)
Status: skeleton built + smoke-tested on sm_89 (mega-graph capture/replay OK;
one fix applied: CUDA-12 `cudaGraphInstantiate` 3-arg). Known defects to fix
first: MAX_EXPERTS 128→256; binning OOB guard; HC coefficient indexing vs real
Qwen4 HC params; state-ring budget vs real GDN state shape; Q8_1 sum-as-half
precision.
Kernel order by measured payoff (roofline-gated):
1. W3A16 grouped MoE GEMM (the stub today) — the dominant decode cost;
2. fattn + fused KV codec (kills the 453-launch class entirely);
3. fused HC+RMSNorm+Q8_1 (exists — verify numerics vs oracle);
4. GDN/conv slot ring + O(1) rollback;
5. DFlash2 drafter + path selector (public spec §2.2) + tree verify K=12;
6. device rejection sampler; end-to-end mega-graph.
Parity gate per stage: logits/greedy vs qwen4-engine oracle; perf vs
ceilings.md (959.6 GB/s read floor; per-kernel budget = bytes/959.6).
VRAM budget: ≤18.0 GB engine peak (plan §3 table) — proven by arena test.

### Decision gate (after Lane A measurements land)
- If fork + cherry-picks + graph opt + dflash policy reaches ≥ ~85% of seppia
  position-matched: continue on fork; Lane B becomes the sovereignty track
  (slower burn, no license entanglement).
- If still < ~70%: Lane B is the primary vehicle; fork maintenance minimal.
Either way the oracle stays frozen and every claim is a position-matched A/B.

## 4. Immediate next actions
- [ ] R1: upstream draft-dflash vs DFlash2-qwen4.gguf compatibility check.
- [ ] R2: LLAMA_FFN_MOE A/B measurement (GPU window needed).
- [ ] R3: cherry-pick #34122/#34307/#33019 → build → A/B (GPU window needed).
- [ ] Evidence pass for Lane B: exact bytes/token from GGUF tensor shapes →
      real roofline; kernel micro-benches; 18 GB partition fit test.
- [ ] Fix the five known bundle defects; commit engine/ skeleton + this plan.

## 5. Ground rules
- No number without a position-matched A/B log (temp 0, seed 3407, same-day).
- Oracle (qwen4-engine) is frozen: no scheduler patches, no M=1 GEMV variants.
- VRAM: engine peak ≤18 GB; seppia keepalive pause/resume around GPU windows;
  never leave the box without a serving path unless explicitly told.
- License: seppia-derived material stays local (BSL-1.1 personal use); njn
  pushes stay clean (OWN-ENGINE charter for engine/).
