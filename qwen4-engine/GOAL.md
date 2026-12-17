# Goal — match seppia's single-4090 stack (added 2026-12-16)

**Goal:** on one RTX 4090, bring this repo's Qwen4-35B-A3B stack to the decode
throughput of seppia's recommended 24 GiB serving config — and keep a running
performance & tuning log against it (table at the bottom).

**Directive update (2026-12-17):** parity is to be achieved by copying seppia's
implementation directly — reading/porting from the local seppia tree
(`~/repo/sophia`: sources + unstripped binary with `.nv_fatbin`, and
`~/repo/seppia`) is explicitly in scope, binary decoding included. Artifacts
push to the local hub (`~/localhub/njn`), **not** github.

Reference config (upstream README, "Recommended 24 GiB serving"):

```
seppia serve <UD-IQ4_XS gguf> \
  --drafter dflash2 --drafter-path <DFlash2> \
  --quant kv=fp8 --embed-host \
  --thinking-answer-reserve 512 --thinking-loop-guard on
```

The deployment that actually runs on this box is `~/repo/sophia/run.sh`
(local seppia build, `build/sm89/seppia`): same UD-IQ4_XS weights,
`--drafter dflash2 --drafter-path .../DFlash2`, `--quant kv=seal2,draft=int8`
(their 852 tok/s HumanEval config — more aggressive than the README's
kv=fp8), `--embed-host`, `--ctx 1048576`, 4 GiB pinned KV-host budget + NVMe
overflow, 24 GiB host-pin cap, suffix corpus from local agent history.
**That is the target to match**, not the README minimum.

## Scoreboard (seppia published 4090 numbers vs our best measured)

| metric | seppia 4090 (v0.7.0) | ours (best measured) | ratio |
|---|---|---|---|
| DFlash2 short+code tok/s | 557.1 | 227.6 (MTP d3, llama.cpp) | 0.41x |
| DFlash2 math tok/s | 831.6 | — | — |
| DFlash2 code tok/s | 1031.9 | — | — |
| live-chat demo | 804.2 (TTFT 41 ms) | — | — |
| 16K prefill | 21,305 | 7,236 (8K, plain) | 0.34x |
| 224K decode | 233.2 | — (128K OOMs on 24 GB) | — |
| VRAM | 19.92 GiB | ~21.6-22 (full offload) | — |
| plain decode anchor | 211.7 (3090, fp8 KV; no 4090 plain published) | 151.8 (4090) | engine gap even vs weaker GPU |

Same-day parity window (23:07, dedicated; identical 5 short prompts, T=0,
256 tok, usage-based counts): MTP d3 median 181.7 tok/s vs seppia 177.1 —
short-burst decode is already at parity. seppia's remaining edges are TTFT
(37 vs ~100 ms) and long-output domain throughput (its 557-1032 numbers come
from the llm-serving-bench suite, not 256-tok bursts). Details: RESULTS.md.

Milestones:

- **M1 engine parity** — our MoE kernel path >= llama.cpp baseline at equal
  residency (gate: test_moe rel-L2 < 5e-3 + same-layer benchmark).
- **M2 2x current best** — >= 455 tok/s short+code class (spec x kernel combo).
- **M3 seppia parity** — 557 / 832 / 1032 tok/s by domain + 20K-class prefill.

## Why seppia is fast — lever decomposition

| # | lever | mechanism (evidence) | our status | work item |
|---|---|---|---|---|
| 1 | DFlash2 block-diffusion drafter (RadixArk, 754 MB, int8) | drafts ~7-token blocks in parallel; target verifies in one batched pass -> MoE weight reads amortized over accepted tokens. 149 -> 470.9 tok/s on 16 GiB; 207.9 -> 337.3 on Inkling 4090; code domain 1031.9 | MTP d3 = 1.50x (227.6); DFlash2 GGUF draft = 218.7, acceptance 0.322 | biggest lever: raise effective acceptance (block drafting, draft=int8, suffix corpus from agent history); spec-aware expert cache (MTP was net-negative with the 4 GiB cache: ~4x expert slots -> misses) [superseded 2026-12-17: windows 6-8 - graft = noise under position matching, AIMD = regression, n-max sweep null; spec track CLOSED per window 8, same-suite upside ~1.15-1.2x; see RESEARCH_REVIEW.md] |
| 2 | Fused sm_89 kernels | Marlin-style register INT4->TC fragments, CUDA graphs, 0 reg spills (cuobjdump-verified), no Python; ~1.4-2x llama.cpp-class at equal residency (their 3090 plain 211.7 > our 4090 plain 151.8) | tc_probe 123 TF/s ceiling; iq4_gemm pipe2 52.8 TF/s (GEMM level); integration open | KERNEL.md milestones 3-4: pipe2 core into moe_kernel.cuh behind tokens/expert threshold; fuse swiglu epilogue + grouped GEMM + graphs |
| 3 | PLE n-gram table (20.5B params) at 0.00 GiB VRAM | pinned UVA / hugepage mmap; rows stream over PCIe behind layer 0, 0.005 ms GPU cost | `-ot per_layer_token_embd=CPU` = plain mmap; page-cache sensitive (2x swings) | pinned + prefetch pipeline; frees ~10.7 GiB VRAM for KV/cache |
| 4 | KV precision ladder + elastic VMM | bf16/fp8/int8/seal2 (2.41-bit); kv-grow maps only active slabs; seal2 saves 3.3-3.6 GiB @512K at 98% of k8v4 speed | unmeasured on our path | -ctk/-ctv fp8 (or q8_0) decode + max-ctx runs |
| 5 | Per-expert LRU GPU cache inside CUDA graphs | 83-97% hit at 12/16 GiB; zero overhead at 24 GiB; bit-exact | llama.cpp `--moe-cache-mib 4096` = 94% hit, 92.7 tok/s (RESULTS.md) | spec-decode interaction (lever 1) |
| 6 | Serving guardrails + suffix drafting | thinking-answer-reserve / loop-guard: bounded thinking, no wasted gen; suffix corpus from agent history feeds tier-2 drafting | none in qwen4-chat | port guardrails; export our agent history to a suffix corpus |

## Physics check

Per KERNEL.md "Arithmetic-intensity note": at decode n=1-8 tokens/expert the
weight-bandwidth ceiling binds (AI ~3.7 FLOP/B, ceiling ~3.7 TFLOP/s at
1 TB/s); TC alone buys only ~1.6x there. ~800+ tok/s therefore requires
speculation to amortize weight reads across verified draft tokens — lever 1
is the dominant term; lever 2 multiplies everything under it and dominates at
prefill, where n is large (their 21K prefill vs our 7.2K).

Path arithmetic (corrected 2026-12-17, research review - see
RESEARCH_REVIEW.md): the earlier "227.6 x ~2 (spec) x ~1.5-1.8 (kernel +
KV/embed headroom) ~= 700-800 tok/s" stacked unvalidated multipliers.
Measured decomposition (agent suite): total gap 2.03x = ~1.7x engine floor
(seppia published plain 245-257 vs our 143.9) x ~1.15-1.2x spec (seppia
~1.8-1.9x vs our 1.59x). Spec parity alone caps at ~260-275 tok/s;
reaching seppia's ~466 agent-suite level requires the engine floor. M2/M3
remain the targets but ride on the engine program, not on spec.

## Measurement protocol

- **dedicated** runs need the card to ourselves: use
  `scripts/test_and_recover.sh` (stop seppia -> bench -> restart). The
  reference seppia itself usually holds ~23 GB (2026-12-16: 23,380/24,564
  MiB), so most daytime runs are **shared** — label them as such.
- Standard matrix (matches RESULTS.md): temp 0, seed 3407, 512 gen tokens,
  1 warmup + 3 runs, report median; prefill on the 8k prompt set.
- seppia-comparable runs: their numbers are llm-serving-bench v3.3 domains at
  T=0 (583-929 tok/s by domain, per run.sh notes); until we can run that
  suite, compare against our short+code mix at the same T/seed and say so.
- Log every run and every tuning sweep in the table below — including
  regressions (e.g. iq4_gemm_pipe) — newest first.

## Performance & tuning log

Newest first. area: perf | tuning | kernel. state: dedicated | shared.
Log every run and every sweep — including regressions.

| date | area | change | decode tok/s | prefill tok/s | state | notes |
|---|---|---|---|---|---|---|
| date | area | change | decode tok/s | prefill tok/s | state | notes |
|---|---|---|---|---|---|---|
| date | area | change | decode tok/s | prefill tok/s | state | notes |
|---|---|---|---|---|---|---|
| date | area | change | decode tok/s | prefill tok/s | state | notes |
|---|---|---|---|---|---|---|
| 2026-12-18 | engine | convert-scratch (pre-quantized MMVQ consumers) ENABLED under GGML_CUDA_GRAPH_OPT=1: whole-graph scratch lifetime + producer writes q8_1 rows on any stream + GGML_CUDA_QUANT_STATS counters; fork commit 816c422, snapshot qwen4-engine/patches/convert-scratch-graphopt.patch, scheduler test qwen4-engine/tests/test_convert_scratch.cpp | — | — | shared | removes duplicate quantize_q8_1 launches for activations feeding 2+ quantized matmuls (attn qkvz+beta/alpha, shared-expert gate/up, ...); scheduler test VERIFIED both modes: ON -> onsite=0 scratch=2, OFF -> onsite=2 scratch=0; model-wide effect to be measured with GGML_CUDA_QUANT_STATS=1 in the next dedicated window |
| 2026-12-18 | kernel | dense_gemm: ported seppia's fused fp-activation int8 GEMV (q8_1 quantize prologue + dp4a row kernel) to kernels/dense_gemm/ — first port of the SEPIA_PORT_PLAN "Consolidated read" item | — | — | shared | GPU correctness gate PASS 5/5 shapes (kernel rel-L2 2.9e-7..8.2e-7 vs same-operand ref); bench 322-653 GB/s DRAM-streaming (32-65% peak, decode shapes); provenance/deviations in kernels/dense_gemm/KERNEL.md; fork integration (replace per-matmul quantize_q8_1 in Q8_0 MMVQ path) not started |
| 2026-12-17 | perf | window 11: engine floor WITH concurrency (GGML_CUDA_GRAPH_OPT=1) | njn2 142.1 / seppiaph 197.7 | — | dedicated | concurrency +11% njn2 (128->142); floor 1.47x->~1.39x; live seppia dflash2 reads 411.5 on agent suite (window-9's 105 was degraded), so practical target is higher than plain-floor |
| 2026-12-17 | perf | window-10 dumps + host_gap: kernel-shape gap | 2125 vs 667 launches/tok | — | dedicated | both GPUs 100% busy -> fusion, not graphs; seppia fused epilogues (silu/swiglu/gated-mix/router) + pruned head (0.14 vs 0.44 ms/tok) + KV codec fused in attention vs our separate quantize_q8_1 0.47 ms/tok (453/tok); port order in SEPIA_PORT_PLAN.md |
| 2026-12-17 | perf | window-10 classify: per-class floor decomposition (njn1 vs seppiaph, ns/tok) | - | - | dedicated | overhead stack (quantize+hyperconn+gemm-fp) 1.63 ms/tok = 26% of our kernel time vs seppia 0.41 (8%) -> THE gap; fuse norm/quant into epilogues+graphs; dense family we win 2.38 vs 3.64; moe 1.02 vs 0.90; attn+gdn 0.44 vs 0.29; kernel ratio 1.18x < wall 1.47x -> host-gap follow-up; SEPIA_PORT_PLAN.md |
| 2026-12-17 | perf | engine-floor window 10 (C2 fixed): seppia-plain under nsys + njn bracket, agent suite n=20 | floor **1.47x** (seppiaph 198.6 / njn2 128.0) | — | dedicated | both traces captured (njn1 325M + seppiaph 89M; 240s flush fix worked); nsys overhead absent this run (njn1 134.9 >= njn2 128.0); njn2 spread 128-155 across runs = position/boost noise; live seppia+dflash2 = 105 on same suite -> seppia's own spec stack is net-NEGATIVE on agent prompts vs its plain 198.6; per-class decomposition via engine_floor_analyze classify next |
| 2026-12-17 | perf | engine-floor window 9: live seppia (dflash2) + njn plain x2, agent suite n=20 | 154.3 njn2 / 131.9 njn1 (nsys) / warm seppia-df2 ~105 | — | dedicated | seppia p1-p3 TTFT 88.9/24.9/15.4 s then 0.2-1.0 s = cold-start artifact, not systemic; nsys overhead ~15% (131.9 vs 154.3); C2 seppia-plain died on `--suffix-corpus` + `--drafter none` (fixed) -> plain-vs-plain floor still missing, rerun queued; logs/engine_floor_window.20261217-170358.* |
| 2026-12-17 | perf | Q4_K head repack A/B (ABBA window, scripts/ab_head_window.sh) | 88.6-89.1 vs 199.2-221.2 orig; -57.7% paired-median | — | dedicated | Q4_K head repack REFUTED: MTP acceptance 0.42-0.59 → 0.00000 (mean len 1.00), smoke gen degenerate (slash-run; rc-only gate passed it), all-reasoning suite probes; 88 tok/s < 143.9 plain floor = pure spec overhead on degraded target; TTFT unaffected; head-bytes lever CLOSED (kernel already ~92% peak BW; draft-side-only variant remains, ~3-4% ceiling); smoke gate now checks output quality; logs/ab_head_window.20261217-154405.* |
| 2026-12-17 | perf | champion decode profile deep-dive (fattn_probe nsys, last-15% kernel window) | - | - | dedicated | output projection = ~17% of decode GPU time: output.weight Q6_K [2048,248320] ~413 MB read at ~925 GB/s (92% of peak, grid 248320); per MTP round = 3 draft GEMVs (447 us) + 1 verify few-GEMM (515 us, grid 15520) = 1.86 ms; 100% of decode kernels graph-launched (launch overhead is NOT the gap); PLE decode traffic ~38 KB/step HtoD (negligible; 2x swing = RAM-pressure artifact, pinned-PLE = stability-only lever); dense-int8 repack predicted NEGATIVE for decode (bytes +40-70% on bandwidth-bound GEMV; Q5_K attn path only 6.6%); MoE expert matvecs 23%, Q8_0 dense matvecs 14% |
| 2026-12-17 | perf | L2 evict-first probe: nsys of champion config (MTP d3 + q8_0 KV + moe-cache 2048, 8k prompt, 256 gen) | - | - | dedicated | scripts/fattn_probe.sh, logs/fattn_probe.20261217-152614.*; total kernel time 0.84 s; attention family 16.1% (gdn_single 4.7%, flash_attn_ext_f16 2.6%, flash_attn_ext_vec 1.0%, top_k_rows 1.3%, indexer 0.5%); the KV-streaming part (vec+mma) = 3.6% of GPU time -> L2 evict-first upside <= ~1% end-to-end, below the ~1% position-matched noise floor -> lever WITHDRAWN, no patch written; seppia restored healthy |
| 2026-12-17 | review | research review of RESULTS/GOAL/WHY-FAST claims (RESEARCH_REVIEW.md) | - | - | - | "2.31x vs 1.50x" spec gap is cross-suite (seppia short+code vs njn llama-bench); same-suite agent: njn 1.59x vs seppia ~1.8-1.9x, engine floor ~1.7x, spec gap ~1.15-1.2x -> spec-parity ceiling ~260-275 (not ~350); "dense already int8" WITHDRAWN (attn_qkv_gate = Q5_K type 13, not Q8_K=15; Q8_K absent from model); PDL inert on sm_89 both engines (gated >= 900); MMQ int8-TC verified live; window 7 decomposition (75-80% engine) reproduced independently; new anchor: Strata 313.6 MTP on same GPU/harness; window 8 "spec track CLOSED" stands |
| 2026-12-17 | tuning | DFlash2 n-max sweep (n=4,6,7,8,10,12 + default), 5 prompts x 512 tok | 168.8 best (n=4) | - | dedicated | logs/tune_window.20261217-145432.summary; n>=6 medians 144-149; df2 stays below mtp-combo champion 229; supports spec-track closure |
| 2026-12-17 | tuning | window 8: length sensitivity, 512-tok gens, agent suite n=20 | 229.6 combo / 204.4 d3-p10 (pos-1) | — | dedicated | gap length-invariant: seppia 469.1 @512 vs 466.2 @256, ours 229.6 vs 229.4 -> 2.04x at both lengths; combo-vs-d3 delta at 512 not position-controlled (d3 ran 1st, ~-10% bias) and matches parity-suite "wash at 512" within uncertainty; spec track CLOSED - remaining gap is engine floor (kernel track) |
| 2026-12-17 | tuning | window 7: reversal test + plain floor, agent suite n=20 | 229.4 anchor / 205.8 ncorpus / 143.9 plain | — | dedicated | reversal FLIPS window 6: position-matched graft effect on champion = +0.8-1.0% (noise) -> window 6's +13.5% was an ordering artifact; window 5 shows monotonic position gradient 186->230 across 6 configs (+23% position 1->6) -> within-window A/Bs unreliable; plain floor 143.9 gives our spec multiplier 1.60x; gap to seppia 2.03x decomposes ~75-80% engine floor (kernel track) / ~20-25% spec multiplier |
| 2026-12-17 | tuning | window 6: combo+graft probe, agent suite n=20 (reversal pending window 7) | 231.2 ncorpus / 214.2 ngram / 203.7 anchor | — | dedicated | graft on mtp-combo champion: +13.5% w/ corpus, +5.2% live-map-only; corpus load verified in-server (SEPSUF01 3,582,738 tok / 1,620,579 keys); seppia warm ref 467.2 @ TTFT 44.7ms; same-config cross-window spread +-11% -> reversal window + plain floor queued |
| 2026-12-17 | tuning | window 5: variant-B floor + mtp fill-in, agent suite n=20 | 229.9 mtp-combo (champion) | — | dedicated | md2 199.1 / md3 199.4 vs corpus 197.9 = null result (floor stays default-off); chain-corpus +6.2% vs chain 186.4 (3-window record -3.5/+10.2/+6.2 = noise band); mtp-d3 203.9; seppia 464.6 @ 45.6ms; ginto-recovery.timer identified as the windows 3-4 mid-window VRAM holder |
| 2026-12-17 | tuning | windows 3-4: 20-prompt held-out agent suite (sessions post corpus build) | 188.3/174.4 chain; 181.7/192.2 corpus | — | dedicated | corpus effect sign-flips across windows (noise band +-10%); seppia TTFT 1573ms median = cold-start artifact, warm = 45-47ms ("we win wall clock" retracted); df2-aimd regression reconfirmed (139.9 vs 167.4 base); 3 configs skipped by recovery-timer VRAM holders |
| 2026-12-17 | engine | --spec-corpus-min-draft N: discard graft drafts < N tokens, fall through to the neural drafter (default 0 = off) | - | - | cpu | variant B; window 5: null effect on the df2 chain (+0.6-0.8%, noise); kept available for agent-traffic experiments |
| 2026-12-17 | engine | SEPSUF01 binary corpus loader: --spec-corpus reads seppia agent.suffix.bin directly (magic sniff, segment-split on sentinel/OOV ids; clamp fix for SA-region over-read) | - | - | cpu | verified in-server: 3,582,738 tokens / 24,999 separators / 1,620,579 keys; pre-fix over-read logged 3,604,480 tok / 45,215 sep |
| 2026-12-17 | engine | llama.cpp patch: --spec-corpus persistent suffix corpus for ngram-map-k/k4v (text or token-id file; consulted when the live map drafts nothing; seppia graft analogue) | - | - | cpu | tiny-model /completion test: 143-tok corpus -> 128 keys, corpus hit drafted 48 tok, draft_n 10 (control: 0 drafts without corpus); chat-mode caveat: template suffix tokens break the last-window match, raw completions OK; GPU matrix pending |
| 2026-12-17 | tuning | df2 AIMD=1 first GPU probe (post segfault-fix) | 127.6 | 160.2 | dedicated | single 246-tok gen, 46-tok prompt, acc 0.343 (116/338), mean len 1.90, graphs 71/0; NOT suite-comparable vs 186.3/164.5; A/B pending |
| 2026-12-17 | engine | llama.cpp patch: --spec-draft-aimd for the dflash family - draft length adapts per round (double when acc*4 >= prop*3, halve when acc*2 < prop, clamp [max(2,n_min), n_max]; seppia SuffixAimd rule) | - | - | cpu | CPU-verified on UD-IQ4_XS + DFlash2: window oscillates 2<->4 with acceptance, 48 tok coherent, 40% acceptance; enable via AIMD=1 ./run.sh df2; GPU-window measurement pending |
| 2026-12-17 | kernel | moe_kernel.cuh TC gate/up E2E layer-0 bench (idle GPU, balanced, median of 10) | — | — | idle | T=2048 46.6->23.0 ms (2.03x), T=512 12.4->7.1 (1.74x), T=64 3.28->2.90 (1.13x), T=8 1.64->1.67 (0.98x); crossover ~64; down still scalar; not wired into llama.cpp |
| 2026-12-17 | tuning | 512-tok confirmation (15 probes): combo vs ref | 201.2 combo / 203.8 ref | — | shared | combo wash at 512 (-1.3%, means 219.3/215.7); moe-cache+ttft pack NOT baked; ref stays mtp3+pmin0.10 |
| 2026-12-17 | tuning | 3-pass validation (15 probes/cfg, 256 tok): combo (cache2g+ttft pack) vs ref | 216.4 combo, 212.9 cache2g, 207.9 ref, 202.9 ttft | — | shared | combo beat ref on all 5 prompt positions at 256 (+4.1%); ttft pack alone neutral; acc 0.51; 512-tok wash -> not baked |
| 2026-12-17 | tuning | Tier-1 rerun (fixed stop-list + hard per-config VRAM gate): ttft pack / moe-cache 2048 / n-sweep | 219.8 ttft, 216.0 cache2g, 190.7 n2, 190.1 ref, 181.0 n4 | — | shared | 5-prompt screen, same window; acc 0.51 ttft/cache2g (= ref), n2 0.57, n4 0.41; ttft+cache2g winners -> 3-pass validation |
| 2026-12-17 | tuning | Tier-1 first pass: ngram-map-k, ngram-mod, df2+ngram-map-k, q4_0 KV | 142.7 / 153.9 / 158.1 / 141.6 | — | shared | 00:38 window, no same-window ref; q4_0 KV p3 outlier 8.6 tok/s; 4 configs OOM'd (sdxs-studio/wangp held VRAM) — stop-list + gate fixed in script |
| 2026-12-16 | perf | parity window vs live seppia (5 prompts x 256 tok, T=0, dedicated) | 181.7 (mtp-d3) | — | dedicated | seppia median 177.1, TTFT 37 vs ~100 ms; df2+q8_0 KV t+d 164.5; RESULTS.md |
| 2026-12-16 | kernel | iq4_gemm pipe2 (BK128 double-buffered) | — | — | shared | 52.8 TF/s, bit-identical to naive; current GEMM winner |
| 2026-12-16 | kernel | iq4_gemm pipe (BN32) | — | — | shared | 38.2 TF/s regression; LSU-pressure hypothesis; kept as failure record |
| 2026-12-16 | kernel | iq4_gemm naive | — | — | shared | 49.5 TF/s, rel-L2 2.09e-4 |
| 2026-12-16 | kernel | tc_probe (wmma fp16 ceiling) | — | — | — | 123 TF/s = 75% of 4090 dense peak (compute-ceiling probe) |
| 2026-12-16 | tuning | chat server: cache 4096, no spec | 76.4-88.3 | — | shared | final qwen4-chat config (2.4-2.9x over 32.3 baseline) |
| 2026-12-16 | tuning | chat server: cache 4096 + MTP d3 | 64.0-68.0 | — | shared | spec net-negative once the expert cache is big |
| 2026-12-16 | tuning | moe-cache-tune sweep best (4544 MiB, share 0) | 92.7 | — | shared | 94% hit rate |
| 2026-12-16 | perf | DFlash2 GGUF drafter | 218.7 | — | dedicated | acceptance 0.322 (87/270), 1 run, not fully matrixed |
| 2026-12-16 | perf | MTP depth 3 | 227.6 | 6561.7 | dedicated | 1.50x plain — current best |
| 2026-12-16 | perf | MTP depth 2 | 220.3 | 6539.7 | dedicated | 1.45x |
| 2026-12-16 | perf | MTP depth 1 | 193.2 | 6553.7 | dedicated | 1.27x |
| 2026-12-16 | perf | plain baseline 8k | 151.8 | 7236.2 | dedicated | README/RESULTS.md table |