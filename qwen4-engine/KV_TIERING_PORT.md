# KV tiering port plan: 1M context in qwen4-engine without seppia

Status: v2 (both research reports merged + P0 audit done).
Goal: `qwen4-engine` serves Qwen4-35B-A3B at 1M tokens on one RTX 4090 (24 GB),
self-contained. seppia (`~/repo/sophia`) is the performance reference only.
GOAL.md already targets this config (1M ctx, seal2-class KV, 4 GiB pinned host
KV + NVMe overflow).

## 1. Why the engine can't do 1M today (measured + audited)

- KV is one VRAM-resident blob per backend type, allocated at `-c` size:
  per-layer 3D tensors `src/llama-kv-cache.cpp:233-234`, single alloc
  `:277-279` -> `src/llama-memory.cpp:73-98`. 8k/32k fine, 128k OOMs (RESULTS.md).
- AUDIT (corrects an earlier guess): KV layer count is ALREADY correct.
  qwen4exp passes `filter_attn = !is_recr` (llama-model.cpp:3489-3496) and the
  cache loop honors it (llama-kv-cache.cpp:165-174), so only the 10 full-attn
  layers get KV. The gap is bits-per-value and allocation strategy: q8_0
  10-layer KV is ~11 GB at 1M and is allocated monolithically upfront.
- 1M at q8_0 on 10 layers ~= 2.8-3.4 GiB class (seppia: 3400 B/token incl.
  indexer) - feasible ONLY with grow-on-demand mapping + low-bit KV + sparse
  attention for usable speed. seppia proves the card can do it.

## 2. Reference architecture (seppia, ~/repo/sophia)

- KV sizes: 40 layers, full-attn every 4th (10), 2 KV heads, dim 256. seal2 =
  2.41 bits/value (per-16-token block means INT4+bf16 scale, WHT rotation,
  Viterbi-coded residuals; means folded algebraically into attention scores).
  Quality vs bf16: KL 0.0046 @4K, top-1 97% (`docs/sealkv.md`).
- VMM heap (`src/core/heap.{h,cpp}`, `qwen4.cpp:312-1076`): reserve full-1M VA,
  map 16K tokens initially, grow 8K steps, 256 MiB headroom; sheds MoE-cache
  slots to make room; CUDA graphs dropped on resize. Log line "kv-grow VMM
  16384/1048576 tokens mapped (120/3400 MiB)".
- Three-region layout: 128-tok BF16 sink + sealed interior (immutable 16-tok
  blocks) + 256-slot BF16 ring (tail 240, seal distance 208 = spec-rollback
  guard). Sealing per decode step (`gqa_decode.cu:536-593`).
- Sparse decode (QSA): indexer scores 4-tok block means, top-512 blocks =
  2048-tok budget per step (`qsa_indexer.cu`, `gqa_decode.cu:1022-1085`).
  Decode KV traffic is O(2K), independent of ctx.
- Parking tiers (host 4 GiB pinned + NVMe 16 GiB) hold conversation KV
  CHECKPOINTS for prefix reuse (LRU + spill, bulk cudaMemcpyAsync restore).
  Live KV never leaves VRAM mid-request (`session.cpp`, `host_ram.cpp`,
  `disk.cpp`).
- MoE LRU: 16.7 GiB pinned host mirror, VRAM slot pool filled by GPU copy kernel
  (`kernels/moe/cache.cu`); slot count is the shock absorber for KV growth.
- embed-host: 0.95 GiB embedding in mapped pinned host RAM, row staging.
- Headline (4090): 264 tok/s @32K, 187 @224K, 108.5 @802K; prefill ~12.7K tok/s.

## 3. Fork map (what exists, what to change)

Fork base = upstream d525f61 + 816c422 + uncommitted work. New KV manager
(no llama-kv-cache-unified.cpp; defrag removed; cell-list attention).

- Allocation: `llama-kv-cache.cpp:65-280` (monolithic per-buft buffers) ->
  replace with VMM grow-on-demand. Pattern to copy: `ggml_cuda_pool_vmm`
  `ggml/src/ggml-cuda/ggml-cuda.cu:689-860` (cuMemAddressReserve/cuMemCreate/
  cuMemMap already implemented for scratch/graphs; VA stability keeps graphs
  valid; note `free()` never unmaps :835+ - need remap-aware free).
- Attention already reads indirect cell lists: `ggml_flash_attn_ext[_rows]`
  (`llama-kv-cache.h:197-204`, `llama-graph.cpp:3328-3330`). Tiering = choosing
  which cells are resident; no attention rewrite needed for residency.
- Dequant-on-read already exists in fattn vec kernels for Q4/Q5/Q8/F8
  (`ggml/src/ggml-cuda/fattn.cu:784-799`, `fattn-vec-quant.cuh`). A custom
  2-4 bit KV format = extend the type table + write path; unsupported types
  SILENTLY fall back to f16 (`fattn.cu:755-773`) - add explicit error + test.
- Write path: `cpy_k/cpy_v` + `ggml_set_rows` builders
  (`llama-kv-cache.cpp:1591-1607`) need a quantize-on-write variant; per-block
  scales = new tensors beside `k_scale/v_scale` (`llama-kv-cache.h:289-290`).
- Hybrid triple cache: attn KV + recurrent state + QSA indexer keys
  (`llama-memory-hybrid-idx.h:14`, `-idx.cpp:55,588,619`). The indexer top-k op
  reads ALL indexer keys per step today -> sparse selection (seppia's QSA) is
  the P2 work; tiering indexer without selection forces full scans.
- Pinned host memory precedent: `ggml-cuda.cu:172-188` (cudaMallocHost),
  mapped-pinned in `allreduce.cu:270-282`; `cudaHostRegister` for mmap'd weights
  :3357-3375. Parking slab = cudaMallocHost/cudaHostRegister + bulk copy.
- NVMe tier: repurpose cell-range `state_write/state_read`
  (`llama-kv-cache.cpp:2589+`, `llama-io.{h,cpp}`) as paging; caution: the
  state-tensor walk (`llama-memory.cpp:134-153`) misses parked cells.
- MoE: `src/llama-moe-cache.{h,cpp}` (2647 ln) exists in the base snapshot -
  inspect before building an LRU arbiter; `--n-cpu-moe` is static today.
- Server gaps not yet traced: slot growth / cache-reuse internals
  (`tools/server/server-context.cpp`, `server-slot-sched.cpp`), `find_slot`
  ring semantics, iswa/dsa variants.

## 4. Phases (each lands with its own measurement gate)

- P0 VMM grow-on-demand KV buffer: reserve VA at max ctx, map ~16K tokens,
  grow ~8K steps on cell fill, unmap on seq_rm; graph-safe by VA stability.
  Effect: stop OOMing at 32k; pay only for used context. Days-weeks.
  (Layer-count audit: already correct, no 4x waste to reclaim.)
- P1 low-bit KV: int8->int4 block scales first (no Viterbi), quantize-on-write
  + fattn-vec extension + CPU reference; quality gate vs bf16. Weeks.
- P2 sparse attention: indexer top-k block selection (seppia QSA equivalent) so
  decode is O(2K); required for 224k+ to be fast, not just allocated. Weeks.
- P3 sealed layout: sink/sealed/ring + per-step sealing + rollback guard;
  enables seal2-grade 2.41-bit compression. Weeks.
- P4 parking tiers: host slab + NVMe checkpoint/restore, LRU + spill; prefix
  reuse across requests (the suffix/curpos behavior). Weeks.
- P5 MoE LRU arbiter + embed-host: dynamic VRAM trade KV<->experts with
  headroom policy; ~1 GiB freed. Weeks.

## 5. Verification protocol (repo methodology)

- Quality gate per KV change: KL / top-1 / cosine vs bf16 on the repo prompt
  set (sealkv.md style); spec-decode acceptance unchanged; output parity for
  P0a/P0b (temp 0, seed 3407).
- Perf gate: position-matched A/B windows (+/-11% spread rule), bench.sh
  matrices; decode tok/s at 8k/32k/224k/800k; prefill tok/s; TTFT; VRAM
  ceiling behavior (grow/shrink logs, moe shedding).
- 1M smoke: startup mapping ~100-200 MiB; full map at 3.4 GiB-class; reuse
  across requests.
- Targets (seppia reference, same card): >=250 tok/s @32K, >=100 @800K,
  prefill >=10K tok/s.

## 6. Risks (ranked)

1. CUDA graph capture + pointer stability (ggml-cuda.cu:2916-3005): KV moves
   must keep VA stable -> forces VMM approach; else recapture storms.
2. Hybrid triple cache: tiering attn KV alone leaves indexer full-size;
   tiering indexer without sparse selection forces full scans per step.
3. Attention kernel type/stride tables (fattn.cu:700-850): new KV format =
   new kernel instances + CPU reference; silent f16 fallback hides regressions.
4. kv_rows indirection: scattered cells hurt coalescing; tier boundaries must
   align to cell blocks.
5. Multi-stream/unified KV (`n_stream` dim, `--kv-unified-per-slot`): parking
   policy must be per-stream/per-block aware.
6. State save/restore + cache reuse: tensor-walk based
   (`llama-memory.cpp:134-153`) won't see parked/NVMe cells.
7. Pinned-memory capacity/failure paths (cudaMallocHost nullptr).

## 7. Open questions

- Does the UD-IQ4_XS GGUF carry indexer tensors, or are they derived? (P2)
- Purpose/state of llama-moe-cache in the base snapshot. (P5)
- Server slot-eviction interplay with parked cells. (P4)
- Exact cpy_k/cpy_v op shape (set_rows vs custom). (P1)