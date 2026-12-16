# Goal — match seppia's single-4090 stack (added 2026-12-16)

**Goal:** on one RTX 4090, bring this repo's Qwen4-35B-A3B stack to the decode
throughput of seppia's recommended 24 GiB serving config — and keep a running
performance & tuning log against it (table at the bottom).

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
| 1 | DFlash2 block-diffusion drafter (RadixArk, 754 MB, int8) | drafts ~7-token blocks in parallel; target verifies in one batched pass -> MoE weight reads amortized over accepted tokens. 149 -> 470.9 tok/s on 16 GiB; 207.9 -> 337.3 on Inkling 4090; code domain 1031.9 | MTP d3 = 1.50x (227.6); DFlash2 GGUF draft = 218.7, acceptance 0.322 | biggest lever: raise effective acceptance (block drafting, draft=int8, suffix corpus from agent history); spec-aware expert cache (MTP was net-negative with the 4 GiB cache: ~4x expert slots -> misses) |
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

Path arithmetic from current best: 227.6 x ~2 (spec) x ~1.5-1.8 (kernel +
KV/embed headroom) ~= 700-800 tok/s. M2/M3 track it.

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