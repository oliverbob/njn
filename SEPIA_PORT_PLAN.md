# SEPIA_PORT_PLAN — parity by copying the implementation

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

## Immediate next steps

- [ ] Rerun `scripts/engine_floor_window.sh` (C2 fixed: no `--suffix-corpus`
      with `--drafter none`; longer nsys flush wait) to get same-day
      njn-plain vs seppia-plain traces → per-class floor decomposition.
- [ ] Digest `~/repo/sophia/engine/prof_eager.sqlite` with
      `scripts/engine_floor_analyze.py dump` → seppia's own kernel mix/times as
      the port target sheet.
- [ ] First port: MoE int8-TC grouped GEMM (`moe.cu`/`moe_q.cu` semantics) into
      QEngine, mirroring the llama-fork TC gate/up (2.03x @ T=2048).