# Why seppia is faster — and the parity roadmap for this stack

Research date: 2026-12-17. Sources: `~/repo/sophia/{README,DESIGN,OWN-ENGINE}.md` +
source tree; our measurements (`logs/parity_window.20261216-230755.*`,
`logs/tune_window.20261217-*`, `results/`); `GOAL.md` lever table.

Same-machine, same-5-prompt parity suite (256 tok, temp 0), medians:

| engine / config | decode tok/s | TTFT ms |
|---|---:|---:|
| seppia (live, 12-16 window) | 177.1 | 37 |
| seppia (live, 12-17 sweeps) | 308.8 / 408.6 | 43 / 47 |
| njn plain (f16 KV) | 146.2 | 107 |
| njn mtp-d3 (no p-min) | 170.6 | 96 |
| njn mtp-d3 + p-min 0.10 | **210.4** | 94 |
| njn df2 n4 + p-min 0.10 | 186.3 | 97 |

seppia's published domain numbers (557-1032 tok/s) are per-domain long-form/code
runs on their harness; on our neutral chat suite it measures 177-409 (run-to-run
variance is large — suffix-corpus warmth and box state move it).

## 1. Mechanisms (evidence: sophia docs + source)

| # | seppia mechanism | source | our status |
|---|---|---|---|
| M1 | Fused INT4->TC (Marlin-style) GEMM/GEMV kernels, `int8` dense preset on 4090; zero reg spills | OWN-ENGINE pillar 7; DESIGN 5.5 `weight_tile.cuh`; README 4090 row | **absent in llama.cpp** (mmv/mmq scalar-dequant path); our custom-kernel track = this lever (tc_probe 123 TF/s ceiling, pipe2 52.8 measured) |
| M2 | CUDA graphs for decode AND conditional graphs for draft/verify cycles (accept/reject on-device, no host round-trip) | OWN-ENGINE pillar 1 | partial: llama.cpp reuses compute graphs (`graphs reused = 22..860` in our logs) but spec verify is not a single conditional graph |
| M3 | Custom low-bit KV (seal2 2.41-bit / k8v4 / int4; FWHT rotation, QJL residuals, per-block scales) -> bandwidth + ctx headroom | DESIGN 5.2, OWN-ENGINE pillar 3 | closest available: `-ctk/-ctv q4_0|iq4_nl` (4-bit, no rotation/QJL). Untested. q8_0 is our current parity winner |
| M4 | Drafter suite: dflash2 block-diffusion (block_size 8 -> 7 drafts), MTP, **hybrid = neural + grafted suffix tree**, checkpoint/restore for graph stability | DESIGN 5.4 (`draft::SuffixIndex`, hybrid), OWN-ENGINE pillar 4 | dflash2 + mtp yes; **no suffix graft**; measured acceptance 0.08-0.32 vs their effective block acceptance. llama.cpp exposes `ngram-*` spec types = our suffix-corpus analogue (untested) |
| M5 | `--embed-host`: 883 MiB PLE read once into mapped pinned host (2 MiB hugepages), 0.00 GiB VRAM, zero-copy | DESIGN 4 memory map | `-ot per_layer_token_embd=CPU` = plain mmap, page-fault sensitive; no pinning flag |
| M6 | L2 evict-first stream attr for KV streaming (protects working set) | OWN-ENGINE pillar 5 | absent |
| M7 | Pinned host staging for prefill; VMM allocator; zero allocs in decode loop | OWN-ENGINE pillars 6/9; DESIGN 4 | partial (llama.cpp avoids per-step allocs; no pinned staging) |
| M8 | Continuous batching | OWN-ENGINE pillar 8 | n/a single-stream parity; explains part of their aggregate demos |
| M9 | Guardrails (thinking-answer-reserve, loop guard) + telemetry + bounded self-adaptation (RSI) over draft len / KV block / L2 hints / prefill chunk | OWN-ENGINE pillars 10/11 | none in-server; our tune_window is the human-in-the-loop version. `--reasoning-format` exists but no reserve knob |
| M10 | Per-expert LRU GPU cache inside graphs (12-16 GiB budgets) | DESIGN/source `kernels/moe/cache.cu` | moot at full residency (-ngl 999); `--moe-cache-mib` exists for CPU-offload case |

## 2. Gap decomposition (measured)

- **Kernel floor**: plain 146 vs their 4090 plain ~211-337 (their 3090 plain 211.7
  already beats our 4090) -> M1 is ~1.4x at equal residency. Not closable by flags.
- **Spec acceptance**: our best effective multiplier 210/146 = 1.44x; their dflash2
  effective ~2.8-4x on-domain -> M4 (block diffusion + suffix graft + guardrails) is
  the largest single delta on chat-like traffic.
- **TTFT**: 94-107 vs 37-47 -> M2/M5/M7 prefill path; partially tunable (-b/-ub,
  --poll, embed placement).
- **VRAM economics**: M3+M5 free ~10.7 GiB (PLE) + KV compression -> bigger expert
  cache / longer ctx; at full residency on 24 GiB this shows up as acceptance
  stability, not raw speed.

## 3. Tuning roadmap

**Tier 1 — flags, testable now via `KEEP_DOWN=1 PROBE_SEPPIA=0 ./run.sh tune`:**
1. `--spec-type ngram-map-k,ngram-mod,ngram-cache` (+ `-md` dflash2 hybrid where the
   loader allows) — suffix-corpus analogue; biggest expected chat gain.
2. KV `-ctk/-ctv q4_0` and `iq4_nl` on target+draft vs q8_0: bandwidth + VRAM;
   verify quality on parity prompts before adopting.
3. mtp n-max {2,3,4} x p-min {0.05,0.10,0.15} fine sweep around the 210.4 winner.
4. TTFT pack: `-b 4096 -ub 1024` / `-ub 2048`, `--poll 100`, `--poll-draft 1`.
5. `--moe-cache-mib {2048,4096}` re-test under mtp+p-min (was net-negative pre-p-min).
6. Guardrail emulation: system-prompt answer reserve + repetition/stop-seq loop
   guard; measure useful-tok/s not just tok/s.

**Tier 2 — server/config:** `-ot per_layer_token_embd=CPU` vs default vs `--no-mmap`
for the PLE table (pinning not exposed; measure the mmap fault cost first).

**Tier 3 — engine track (the 1.4x lever, = repo mission):** integrate
`iq4_gemm_pipe2` into `moe_kernel.cuh` behind a tokens/expert threshold (TC dispatch
landed in 77e1997), fused swiglu epilogue, then CUDA-graph the spec cycle in a custom
engine; own KV codec (seal2-class) if llama.cpp ceilings out.

**Not closable in llama.cpp:** seal2 trellis KV, hybrid suffix graft into dflash2,
continuous-batching aggregate numbers, RSI adaptation loop.

## 4. Protocol

Every Tier-1 item goes through `scripts/tune_window.sh` (stop seppia -> measure ->
restore; `KEEP_DOWN=1 PROBE_SEPPIA=0` for fast loops). Winner baked into
`scripts/fullvram_serve.sh` defaults + `GOAL.md` perf log.