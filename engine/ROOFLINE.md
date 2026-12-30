# ROOFLINE — Qwen4-35B-A3B on RTX 4090 (sm_89)

**Date:** 2026-12-25 · **Sources:** `engines/seppia/src/models/qwen4/arch.h` (reference
engine's own model definition), GGUF tensor list (`llama-gguf` dump), measured silicon
ceilings (`engines/seppia/docs/ceilings.md`: **959.6 GB/s** read-only streaming floor,
L2 5.04 TB/s ≤64 MiB, 2.3x cliff >72 MiB), RESULTS.md measured reads.

## 1. Model architecture (confirmed)

| property | value |
|---|---|
| hidden | 2048 |
| layers | 40 (+ blk.40 MTP/nextn layer) |
| attention split | 30 GDN (k16×128, v32×128, conv k=4) + 10 full-attn every 4th (q16×256, kv2×256, rope64) |
| MoE | **all 40 layers**, 256 experts, top-8, expert inter 512, shared-expert inter 512 |
| hyper-connections | count 4, low-rank 256 (hc_dim 8192) |
| QSA indexer | full-attn layers only; q4×128, kv1×128, budget 2048, compress 4 |
| vocab | 248,320 (head = 248320×2048, Q6_K in njn format) |
| PLE | layer 1, host-mmap n-gram table (0 GiB VRAM) |

## 2. Bytes per decode step (weights only, M=1)

| block | params/step | format | bytes |
|---|---|---|---|
| MoE routed (8×2048×512×3, ×40 layers) | 1.007 B | IQ4_XS 4.25 bpw | 535 MB |
| MoE shared + router (×40) | 146 M | IQ4_XS/mixed | 77 MB |
| GDN proj (qkv 8192×2048 + out 4096×2048, ×30) | 755 M | q5_k/q8_0 ~6.5 bpw | 619 MB |
| full-attn proj (q+kv+o+indexer, ×10) | 199 M | ~6.5 bpw | 162 MB |
| output head | 508.6 M | Q6_K | 419 MB (measured read ~415 ✓) |
| **njn-format total** | | | **≈ 1.81 GB** (njn measured ~1.6 — dense-quant assumption conservative) |

**Target format (plan §3):** experts 3.125 bpw (450 MB) + dense ~4.5-5 bpw (535 MB) +
**pruned head** (~134 MB, seppia's 0.14 ms/tok head read) ≈ **1.12-1.15 GB/token** —
the plan's 1.15 GB figure is internally consistent and *requires* the pruned head +
densified dense path. Format work is load-bearing, not optional.

## 3. Ceilings (959.6 GB/s measured read floor)

| bytes/token | ceiling tok/s |
|---|---|
| 1.81 (njn format, estimate) | 530 |
| 1.60 (njn measured) | 600 |
| 1.35 | 711 |
| **1.15 (plan target)** | **834** |

The 750-850 goal sits at **≤1.28 GB/token** — i.e. 85-95% of the measured bandwidth
roofline. There is almost no slack: every kernel must run near roofline.

## 4. Why M=1 caps njn, and what K-batched verification unlocks

- njn plain decode: 118.98-151.8 t/s measured = **12-25% of even the conservative
  600 ceiling** → the engine floor is *achieved bandwidth* (small GEMVs, launch gaps,
  quantize tax), not bytes alone.
- Spec decode with M=1 serial verify: each draft token costs a full weight stream →
  effective bytes/token stays 1.15-1.6 regardless of acceptance → ceiling stays
  ~600-834 and measured lands ~218.7 (dflash2, Dec) because verify is serial.
- **K=12 batched verify** (plan's core): one weight stream serves up to 12 candidates.
  At DFlash2-class acceptance ~4.5-6 tok/step (Inco DFlash2 mean 5.97; seppia perf
  telemetry shows accept=4.20/rnd): effective 1.15/4.5 ≈ **0.256 GB/token → BW ceiling
  ~3,750 tok/s**. seppia's measured 557-1032 then implies short-ctx decode is bound by
  per-step latency (verify compute, draft cost, round overhead), not bandwidth — which
  is exactly what fusion + mega-graph + zero-sync arena design attacks.
- Long ctx flips it back: KV reads at 235k ctx ≈ 10 layers × 235k × 2(K,V) × 2 kv-heads
  × 256 dim × 0.30 B (seal2-class) ≈ **0.72 GB/step** — comparable to the weight stream.
  Combined ceiling ~513; seppia measured 233 @ 224K (45% efficiency — same efficiency
  class as everything else). → 2.5 bpw paged KV + host tiering is mandatory for the
  ctx envelope, matching the plan's 1.6 GB KV pool.

## 5. GDN state-ring budget — plan defect, quantified

seppia-precision (fp32) state per slot:
30 layers × (conv 3×8192 + rec 32×128×128) × 4 B = **65.9 MB/slot**.

| K slots | fp32 | fp16 |
|---|---|---|
| plan's 12 | **790 MB** | 395 MB |
| plan budget | 250 MB | — |

The plan's 0.25 GB ring fits **~3-6 slots, not 12**. Options: fp16 state (recurrent
drift risk at long ctx), K=6 ring (395 MB fp32), or re-budget +0.54 GB (18.54 GB peak
still leaves ~6 GB for MuseTalk + reserve on 24.5 GB). Decision needed before
`gdn_conv_slot.cuh` is written.

## 6. Measured today (three windows; machine-state caveat — read carefully)

Harness: `scripts/gpu_window.sh` (seppia stopped + auto-restored) →
`scripts/njn_window_matrix.sh` (llama-bench pp8192/tg512 -r5 --no-warmup;
llama-cli dflash2 exact Dec command; page-cache pre-warm).

| config | W1 13:23 | W2 13:43 | W3 13:48 (pre-warm, -r5) | Dec doc |
|---|---|---|---|---|
| plain tg512 | 118.98 ± 11.25 | — | 112.52 | 147.85 ± 0.89 |
| plain + graph-opt | 131.64 (+10.6%) | — | 113.95 (+1.3%) | (window-11: +9.7%) |
| dflash2 | 152.7 | 116.1 / 155.2* | 138.2 | 218.7 |
| dflash2 + graph-opt | 147.2 | 155.2* | 149.4 (+8.1%) | — |
| peak VRAM | 22,139 MiB | 22,158 | 21,011 (orphan whisper killed) | ~21.6-22 GiB ✓ |

\* W2 ran the two dflash2 variants back-to-back under a transient az-vision process.

**The decisive fact: the model side is bit-identical to December.** Acceptance
87/270, mean len 3.17, per-pos (0.800, 0.475, 0.325, 0.250, 0.150, 0.100, 0.075) —
identical in every run (temp 0, seed 3407 ⇒ deterministic). Only wall time moved
(112-155 vs 218.7 t/s) ⇒ the swing is **machine state** (user-active box,
persistence mode off ⇒ clock variability, page-cache pressure), not the engine.

**Correction:** W1's "+10.6% graph-opt" did NOT replicate in W3 (+1.3%); the
dflash2 graph-opt delta flipped sign across windows (-3.6%, +8.1%). Single-window
deltas on this box are noise. December's +9.7% (recover-wrapped, quiet box) stands
as the only trustworthy graph-opt number.

**Implication:** definitive A/B needs a quiet window (~10-15 min, no user activity;
persistence mode is OFF and needs sudo to lock clocks — user-side). Harness ready:
`./qwen4-engine/scripts/gpu_window.sh bash qwen4-engine/scripts/njn_window_matrix.sh`.

## 7. Implications for engine/ (priority order)

1. **Format budget first**: 3.125 bpw experts + pruned head artifact + ~4.5-5 bpw
   dense are what make 750+ physically possible. Without the pruned-head tensor
   artifact (a conversion job, not a kernel), ceiling is ~711.
2. **K-batched verify is the tok/s source** (M=1 caps at ~600-834 BW-bound no matter
   how good the kernels are). State ring must be re-budgeted (§5).
3. **Per-step latency is the short-ctx bound** once amortization works: fusion,
   mega-graph, zero-sync arena — the bundle's architecture is correct for this.
4. **KV tiering for the ctx envelope**: 2.5 bpw paged KV + host parking; 235k ctx is
   KV-read-bound (0.72 GB/step).
5. Parity gate unchanged: qwen4-engine oracle, temp 0, seed 3407.
