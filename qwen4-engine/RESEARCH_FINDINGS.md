# Research findings — external techniques vs our measured gaps

2026-12-18. Each item: what was found, which of our measured gaps it attacks
(classify table from logs/engine_floor.20261217-193338.*), expected effect,
effort/risk. Gaps recap (ns/token, njn vs seppia): quantize-overhead 480/14,
hyperconn-misc 840/3, gemm-fp 347/0, attn-flash 260/130, head+sampl 804/476,
launches/token 2125/667, wall 1.47x vs kernel-time 1.18x, spec multiplier
~1.5x vs ~2.5-4x.

## 1. Pruned / coarse-fine LM head  [attacks: head+sampl 804 vs 476]

- "Fast LM Head via Coarse-Fine Decomposition and Tile-Wise Weight Clustering"
  (IEEE TC 2026): two-stage head — cheap coarse pass over clustered/subset
  weights, exact logits only for candidate rows.
- Hyperplane-routing variant (openreview I02VQSYShw): route hidden state
  through log2(V) hyperplane decisions, O(L*d) instead of O(V*d).
- Seppia's own trace class names (pass1_ / seed_exact / refine_plane /
  verify_finalize) are exactly this cascade — the reference engine already
  ships it.
- Why it fits us: our head is a full 248320x2048 Q6_K GEMV (~413 MB) at ~92%
  of peak BW per token; BW-bound means tiling won't help, only fewer bytes.
  Coarse-fine cuts bytes per token by 2-4x if the candidate set is right.
- Risk: quality. The Q4_K head repack failed because it degraded the target
  outright. Coarse-fine is different: exactness is per-token verifiable
  (candidate set must contain the argmax; fall back to full pass otherwise).
  Gate it with the equality test the spec track already uses.
- Effort: medium. New head kernel + verify/fallback path.

## 2. Upstream llama.cpp decode-kernel wins  [attacks: dense-q8/attn-q5k decode]

- PR #26079: per-HW, per-quant mvq->MMQ crossover. MMVQ re-decodes weights
  per output column; MMQ decodes once into smem and reuses. +22-49% at
  ne11=8 on K-quants (sm_120/sm_121 data). Our fork predates it.
- PR #33019: split gate/up weight reads in small-k MMVQ: +5-20% decode.
- PR #26477: quantized lm_head decode GEMV with 64-row tiled weight layout
  for coalesced loads (OpenCL backend, but the layout idea ports).
- Effort: low-medium (cherry-pick + port). These are exactly the
  "decode matvec family" where we are ~parity with seppia; upstream wins
  compound with #1.

## 3. Specialized decode attention  [attacks: attn-flash 260 vs 130]

- Seppia's attn class decomposes into decode_m1 / decode_lb / decode_tc /
  decode_seal / decode_paged — purpose-built decode kernels per KV regime,
  not a generic flash-attn ext.
- FlashInfer-style GQA decode kernels reported ~1.6x SDPA speedup (cider,
  MLX port); flashinfer PR #2370 adds pretransposed GDN decode kernels
  (Blackwell-focused; we already win GDN: 189 vs 234 ns/tok, no action).
- Effort: medium-high. Our 260 ns/tok is a generic kernel doing decode work
  with prefill-shaped tiling.

## 4. Drafter policy, not drafter weights  [attacks: spec multiplier 1.5x vs 2.5-4x]

- EAGLE-3: feature-fusion drafter, flat ~70-80% acceptance across positions.
- ValuSpec (arXiv 2610.31338): candidate valuation BEFORE target verify;
  retained-candidate acceptance 48-71% -> >86%. Cheap, drafter-agnostic:
  score drafts, verify the good ones.
- "How Far Can Draft Trees Go?" (arXiv 2612.18604): throughput-oracle tree
  sizing; +9.2% avg / +24.4% max over native EAGLE-3.
- ChainFlow (arXiv 2611.08669): beats EAGLE-3 by 39% and DFlash by 11% in
  vLLM at matched drafter size — directly relevant, DFlash is our drafter
  family.
- Our window-8 closure said spec-track upside was ~1.15-1.2x on OUR suite
  with OUR drafter; these results suggest the ceiling was policy, not weights:
  tree shape + candidate valuation, no new training.
- Effort: medium (policy in the existing hybrid chain; no new weights).

## 5. Megakernels / MPK  [attacks: launches 2125 vs 667, host gap]

- Mirage Persistent Kernel (OSDI'26, arXiv 2512.22219): compiles a whole LLM
  into one persistent megakernel; SM-level task graph on-device.
- Spheron trace: 1.65M launches = ~14.6% of TRT-LLM inference time — the
  launch-overhead tax is real and sized.
- Full adoption = replacing the engine; not sane. But it sizes the prize:
  our 1.47x wall vs 1.18x kernel gap (~0.3x) is exactly this tax plus
  fusion misses. Near-term substitute stays: graph capture coverage +
  epilogue fusion (convert-scratch was step one, measured neutral e2e).
- Status: north star, not action item.

## 6. Fused-GDN state residency  [no action]

- GEAK tuning notes + flashinfer: decomposed GDN pipelines that round-trip
  state through HBM 5+ x/token are 10-50x slower than kernels holding S in
  registers/LDS. We already hold gdn_single fused and beat seppia on it
  (189 vs 234 ns/tok). Confirms the win we have; nothing to port.

## Priority if executed

1 (head coarse-fine) and 2 (upstream decode picks) are the cheapest wins
against measured gaps; 4 (drafter policy) is the biggest multiplier but
touches the closed spec track's assumptions; 3 is medium-cost parity work;
5 stays a north star.

## Post-measurement updates (2026-12-18)

- The head GEMV runs at ~98% of peak bandwidth (415 MB in ~442 us): the
  "fix kernel efficiency" angle is dead; only byte reduction (coarse-fine,
  item 1) can beat it, and that is parked behind the Q6_K dump anomaly
  (fp16-NaN bit patterns in ~0.7% of block d fields, unexplained).
- Fused MMVQ v1 (per-CTA shared-memory quantize prologue) is bit-exact but
  20-25% slower on decode (position-matched A/B): every CTA re-quantizes the
  same activation row and the tuned small_k/halve variants were bypassed.
  Conclusion: fusing quantize into the matvec only works producer-side
  (q8_1 side-outputs, convert-scratch extension), not as an in-kernel
  prologue.
- Revised per-token waste targets: quantize launches 477 us, per-layer HC
  Q6_K GEMVs 343 us, gemm-fp stragglers 347 us. Item 1 is deprioritized;
  new order: (a) producer-side q8_1 side-outputs, (b) HC projection fusion,
  (c) gemm-fp stragglers, (d) drafter policy, (e) megakernels as north star.

### External confirmation of the producer-side design (2026-12-18 search)

- Infernix commit 3cdc998 ("quantize the shared Q/K/V activation once per
  layer"): mmvq eligibility test + prequant dispatch so one quantize serves
  all three projections — the same quantize-once-per-activation pattern our
  convert-scratch implements at graph level.
- InferFlux GEMV kernel architecture notes: Q/K/V share input-norm activations
  and gate/up share post-attn-norm activations; pre-quantized (Q8_1/int8)
  activations computed once and reused save 2-5 redundant quantizations per
  layer.
- Read-across for our remaining 454 quantize launches/token: those are
  single-consumer activations where quantize-once cannot help; the win there
  is producer-side q8_1 side-outputs (matmul producers emit q8_1 rows like
  rms_norm already does), which removes the launch with zero redundant work
  and a smaller write than the fp32 dst it replaces. In-kernel prologue
  fusion is confirmed dead (fused-MMVQ v1 measurement above).