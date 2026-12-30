# Roadmap (njn)

Status key: done / in progress / proposed. Detailed plans live in
`qwen4-engine/KV_TIERING_PORT.md` (KV tiering) and `qwen4-engine/spec/IMPLEMENTATION.md`
(speculation GPU work). This file is the index of everything proposed or landed, in
order, with gates.

## Done

- opencode config: provider `limit` entries must mirror the engine's LIVE context —
  `SEPPIA_CTX` (524288 via .env), not the 1048576 script default. The stale 1048576
  claim let sessions grow past the engine's real ceiling; the compaction prompt then
  left the engine ~248 tokens of room, the summary came back truncated, and OpenCode
  failed with "Compaction summary reached the output token limit" / "Response still
  truncated after two output token limit continuations". Fixed 2026-12-29: njn +
  seppia entries set to context 524288, input 458752 / 491520, outputs unchanged.
- `run.sh`: CTX default 8192 -> 32768 (measured ceiling for qwen4-engine on a 24 GB
  card; 128k OOMs).
- Models moved to repo-root `./models` (real copies of UD-IQ4_XS, DFlash2,
  DFlash2-qwen4.gguf); `/models/` gitignored; `qwen4-engine/models` symlink removed;
  all scripts repointed (run.sh, fullvram_serve.sh, bench/window scripts, kernels/moe
  tools).
- DFlash2 drafter weights resolved locally (`models/DFlash2-qwen4.gguf`); no sophia
  dependency for serving.
- KV tiering port plan drafted and audited (KV_TIERING_PORT.md). Audit correction: KV
  layer count is already correct (10 of 40 layers via filter_attn); the real gap is
  bits-per-value (q8_0 ~11 GB at 1M) and monolithic up-front allocation.
- Speculation design ingested: `qwen4-engine/spec/` (suffix_draft.h, tree_spec.h,
  spec_sim.cpp, IMPLEMENTATION.md). Sim + unit tests run locally under ASan/UBSan;
  losslessness property (spec output == plain greedy, token for token) verified.

## In progress

- P0: VMM grow-on-demand KV. ggml-backend `map_range` buffer hook + CUDA VMM buffer
  type (reserve VA at -c size, map physical on demand) + llama-kv-cache
  `ensure_mapped()` triggered from `apply_ubatch`. Gates: builds; `-c 1048576` loads
  without up-front KV alloc; grow log lines appear; `NJN_KV_VMM=0` eager path unchanged.

## Proposed (ordered; each has a gate before the next)

KV track (KV_TIERING_PORT.md phases):

1. P1 low-bit KV codec: int8 -> int4 block scales first; quantize-on-write +
   fattn-vec extension + CPU reference. Gate: KL/top-1/cosine vs bf16 within seppia
   seal2-class bounds; spec-decode acceptance unchanged.
2. P2 QSA sparse attention: indexer top-k block selection so decode is O(2K tokens).
   Gate: decode tok/s at 224k+ within 2x of 32k.
3. P3 sealed sink/ring layout + per-step sealing + spec-rollback guard. Gate: equality
   gate holds with sealing on.
4. P4 parking tiers: host pinned slab + NVMe checkpoint/restore, LRU + spill. Gate:
   prefix reuse restores without re-prefill; output unchanged.
5. P5 MoE LRU arbiter + embed-host. Gate: VRAM trade KV<->experts keeps 1M working;
   inspect llama-moe-cache first.

Speculation track (spec/IMPLEMENTATION.md gates A-G):

0. Profile plain decode first: name top 5 kernels + idle gap per token (~6.6 ms today;
   seppia ~4 ms). No optimization before this.
A. Base step fixes (fused GDN decode, graph capture, MoE batch-1). Gate: >= ~200 tok/s
   plain, bit-identical outputs.
B. Verify pass with rows = 1 through the new path. Gate: identical tokens to A.
C. Chained (no-branching) suffix drafts from SuffixIndex. Gate: token-for-token equal
   to plain greedy over the whole bench; accept > 1 on code.
D. Tree drafts + tree mask + GDN slots. Gate: still equal to plain greedy; compare
   tok/s to C.
E. Dedup MoE verify + fused-argmax LM head. Gate: tok/s at fixed rows goes up.
F/G. Neural drafter (DFlash2 weights or the model's MTP head) feeding the same tree.
   Gate: beats suffix-only on non-repetitive categories.

Cross-cutting:

- Wire CHAIN=1 + CORPUS (ngram-map-k prefix + persistent suffix corpus) into df2 serve
  mode as an opt-in. Default off: position-matched A/Bs measured grafting neutral to
  regressive.
- Replace fattn's silent f16 fallback for unknown KV types with an explicit error +
  test (regressions hide there).
- Benchmark with llm-serving-bench v3.3 category prompts (short/code/agent/long) at
  temp 0, per category + accepted tokens/round; not one repeated paragraph.
- Invariant for every step on both tracks: temp-0 output identical to plain greedy
  token for token. If a step changes tokens, it has a bug.

## Open questions

- Does the UD-IQ4_XS GGUF carry QSA indexer tensors, or are they derived?
- Purpose/state of llama-moe-cache in the base snapshot.
- Server slot-eviction interplay with parked cells.
- Exact cpy_k/cpy_v op shape (set_rows vs custom) for quantize-on-write.