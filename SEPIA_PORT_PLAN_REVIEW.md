# SEPIA_PORT_PLAN — review against the REAL seppia (v2, 2026-12-17)

Directive: review the parity plan; the pattern is seppia's implementation —
**`~/repo/seppia` = `sfumato-ai/seppia` main @ `661ae11`** (fresh clone).
QEngine (`njn/engine`) is out of scope ("leave qengine alone"); the port
target is the **llama.cpp fork in `qwen4-engine/`**.

This supersedes v1 of this review, which anchored on `~/repo/sophia`.

## 0. Source of truth (corrected — this invalidates parts of v1)

- `~/repo/sophia` is the **user's failed attempt**: 220 commits, **zero shared
  history** with upstream seppia; its `engine/` Rust tree is the dead-end the
  plan's "target sheet" came from; its C++ `src/` is a divergent imitation
  (e.g. sophia keeps one 3500-line `s8tc.cu` where upstream splits
  `s8tc{,_fused,_repack}.cu` + tiles/device headers; upstream has
  `moe/s8tc_{up,down}.cu`, `fp8_a16`, `expert_tier`, `spec_policy` — sophia
  has none of those).
- Consequence: **njn's historical "seppiaph" measurements (windows 9–11:
  plain 197.7–198.6, agent 411–469) were taken against the failed attempt**,
  not against real seppia. Every doc that treats sophia as "seppia"
  (`WHY-FAST.md` — now deleted from disk when the clone replaced the notes
  dir; its substance survives only via citations in njn docs — GOAL.md,
  RESEARCH_REVIEW.md, SEPIA_PORT_PLAN.md) describes the imitation.
- v1's headline finding stands and is strengthened: the plan's target sheet
  (`prof_eager.sqlite`) came from the dead-end Rust engine. v1's *pattern
  source* (sophia's C++ tree) was wrong; corrected here to upstream.

## 1. Re-baseline: the real target numbers

Published (README @ upstream, v0.7.0=`9ab6bfe`, RTX 4090, llm-serving-bench
v3.3, T=0): **557.1 short+code / 831.6 math / 1031.9 code** tok/s, 25.0 ms
median TTFT, 19.92 GiB; **21,305 tok/s 16K prefill**, 17,760 224K prefill;
agent domain **245.4 plain / 523.8 DFlash2** (per RESEARCH_REVIEW's citation
of the README tables); `seppia bench` refresh: **207.9 plain / 337.3 spec**.

njn's measured anchors: champion 229.6 (agent suite), plain floor 143.9,
fork+concurrency 142.1. True gaps:

| quantity | vs sophia proxy (old) | vs real seppia (new) |
|---|---|---|
| agent suite | 229.6 / 466 = 2.03x | 229.6 / 523.8 = **2.28x** |
| engine floor (plain) | 143.9 / 198.6 = 1.38x | 143.9 / 245.4–256.7 = **1.71–1.78x** |

**Action 0: build upstream (sm_89) and re-run the agent suite + an nsys window
on a dedicated GPU, replacing the sophia-proxy baseline everywhere before
further kernel work.** njn has been optimizing against a weaker imitation.

## 2. What upstream actually is (verified @ 661ae11)

Same architecture njn's docs describe (sophia imitated it faithfully):
q8 activation chain, fused GEMV epilogues, GraphCache widths 1–8 + conditional
SWITCH graphs, zero-alloc decode (arena/bump + VMM heap), embed-host PLE,
k8v4/seal2 KV, pruned unembed head, GDN fused recurrent, dflash2+suffix+hybrid
drafter. The **4090 preset** (`src/gpu/profile.cpp:122`): dense=**int8**,
kv=**k8v4**, moe_down=split_k, prefill=pinned_algo, sliding=split_1024_l2,
ctx auto-fit ≤512K, chunk 2048, drafter=dspark (CLI upgrades to dflash2),
embed-host, vision off.

**Upstream has evolved past everything njn measured** (Track 1–3, Wave 2/4,
Phase 4A/4B/4C-1 commits):

- **4A** — router roofline, **MoE S8TC** (int8-TC MoE up/down, BT=2), HC
  gated_mix/silu, S8TC 2-stage prefetch (`moe/s8tc_{up,down}.cu`).
- **4B** — spec: **EVICT tree, 2-pass cascaded DFlash2, online DraftPolicy**
  (`models/common/spec_policy.{h,cpp}`), verify_rows=48.
- **4C-1** — QSA attn, HC combine, pruned_unembed, MoE up roofline passes.
- Also: `fp8_a16` dense M=1..32 kernels; `expert_tier*` placement policy; GDN
  **zero-atomic streamed slots** + fused conv1d+recurrent deferred
  (`gdn/slots*.cu`); solo mega-graph; L2 persist; m≤32 pruned head/router/
  dense; persistent wgemm; `suffix_drafter.{h,cpp}`. (NVFP4/W4A4/120a items
  are Blackwell-only — irrelevant to the 4090 target.)
- Engineering discipline worth copying: `AGENTS.md` (pre-merge gates, perf
  lint, nsys red-flag list), `docs/PERF_ENGINEERING.md`, `docs/ceilings.md`,
  fail-closed 6-gate roofline rule (commit e607a4e).

## 3. Mechanism → source map (upstream paths; replaces v1's sophia cites)

| mechanism | upstream file(s) |
|---|---|
| q8 activation chain (producers emit q8; no standalone quantize kernels) | `src/kernels/dense/gemv_q8_quant.cu`, `s8tc_fused.cu`, `gemv_silu.cu`, `gemv_gated_mix.cu`, `gemv_swiglu.cu`, `gemv_topk.cu` |
| int8-TC dense GEMV (4090 preset default) | `src/kernels/dense/s8tc.cu`, `s8tc_repack.cu`, `s8tc_tiles`/`_device` headers, `gemv_dp4a.cu` |
| router fused softmax+topk | `src/kernels/dense/router.cu` (4A roofline) |
| MoE decode up/down (+int8-TC variant) | `src/kernels/moe/{up,down,route,repack,cache}.cu`, `s8tc_up.cu`, `s8tc_down.cu`, `decode_formats.cuh` |
| GDN recurrent (fused conv+norm+gated+q8; slots) | `src/kernels/gdn/{recurrent,conv1d,norm_gated,slots,slots_commit}.cu` |
| QSA/GQA attention + indexer | `src/kernels/attn/` (decode_*, gqa_*, qsa_indexer, seal/kv codec) |
| pruned head | `src/kernels/head/{pruned_unembed,radix,select,bitmask,slots}.cu`, `src/models/common/{pruned_head.h,head_policy.h}` |
| spec stack (EVICT tree, cascade, DraftPolicy) | `src/models/common/{spec_policy,suffix_drafter,suffix,dflash2*}.cpp`, `src/models/qwen4/{spec,batch}.cpp` |
| graphs / zero-alloc memory | `src/core/{graph,arena,heap,l2_window,dma_batch}.cpp`, `src/models/common/graph.h`, `src/models/qwen4/{forward,qwen4,state}.cpp` |
| KV tiering / expert tier / serving | `src/tier/`, `src/models/common/expert_tier*.{h,cpp}`, `src/engine/{live,scheduler,session}.cpp` |

## 4. Corrected priority list (fork target; QEngine untouched)

0. **Re-baseline** (Action 0 above). Everything downstream re-anchors here;
   several njn verdicts were measured against the proxy and must be re-checked
   (below).
1. **Keep `GGML_CUDA_GRAPH_OPT=1`** (+9.7% decode / +43% prefill, measured;
   upstream Track 1 is the same overlap philosophy — "runtime, graph, overlap").
2. **q8-chain kernel-count reduction** — the quantize class (0.47 ms/tok in
   njn's trace) dies when producers emit q8 (sources above). Fork-side ceiling
   per njn's own fuse measurements ≲13% of kernel time; gate on a window-10
   class re-measure, position-matched.
3. **GDN fused recurrent + slots** — attn+gdn class 0.44 vs 0.29 ms/tok;
   upstream `gdn/recurrent.cu` (2.2k lines) + `slots*.cu` are the reference.
4. **MoE decode — reopen njn's "leave as-is" verdict.** That verdict predates
   upstream's `moe/s8tc_{up,down}.cu` (4A). njn's *own* fused-MoE TC port lost
   (0.33–0.65x) — that killed njn's port, not upstream's design. Measure
   upstream's S8TC-MoE shape against native MMVQ before deciding.
5. **Head**: pruned unembed (0.44 vs 0.14 ms/tok class) — still a model-format
   change; keep parked behind a repack pass + quality gate.
6. **Spec — reopen the closure.** njn's "spec track CLOSED" was measured
   against the sophia-era stack; upstream's agent multiplier is 2.13x
   (523.8/245.4) vs njn's 1.59x, and upstream now ships EVICT tree + cascaded
   2-pass DFlash2 + online DraftPolicy. Porting those into the fork is heavy,
   but the closure verdict never saw the real stack.

**Carry-over verdicts to re-verify at re-baseline (not settled):**
- "Do NOT port s8tc decode GEMV" was based on sophia's dense-tc class
  (3.72M ns/tok). Upstream's int8-dense path has had 4A/Track-2/3 work since;
  decide with fresh numbers, don't assume.
- Still closed (njn-measured, proxy-independent): L2 evict-first (probe ≤1%),
  PDL on sm_89 (gated ≥900 upstream too), Q4_K head repack (quality collapse),
  njn's own fused-MoE TC port as written.

## 5. Plan-document corrections (apply to SEPIA_PORT_PLAN.md)

- "Target sheet — sophia engine/prof_eager.sqlite" → **dead** (failed attempt's
  Rust engine). Replace with a fresh nsys window of the upstream build.
- "First-port read: engine-kernels/src/moe_q.cu" → **dead**; use
  `src/kernels/moe/{up,down,s8tc_up,s8tc_down}.cu`.
- All `~/repo/sophia/...` cites → `~/repo/seppia/src/...` (paths in §3).
- WHY-FAST.md was deleted with the old notes dir; if its content is wanted,
  it must be reconstructed from njn docs (it analyzed sophia anyway).