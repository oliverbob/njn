# OWN-ENGINE.md

## Goal

Build an original LLM inference engine under your own license.  
The engine will use **publicly documented techniques** (NVIDIA CUDA documentation, published research on attention, paged KV caching, speculative decoding, Tensor Core MMA) and **original code written by your team**. It will not derive from, translate, or port any existing engine source code.

**Top priority:** The engine must run the same models that seppia supports — starting with **Qwen4-35B-A3B** and the **DFlash2 drafter** — based only on public documentation and the publicly available weight files. Model weights are data; your engine code is original.

---

## Non-Goals

- Do not read, translate, or restructure another engine's `src/` files.
- Do not copy kernel launch patterns, variable names, comments, or control flow from any existing implementation.
- Do not rely on unreleased or proprietary specifications that you do not have rights to use.

Also out of scope for the first engine: vision/multimodal inputs, audio, multi-GPU / tensor parallelism, training or fine-tuning, and non-CUDA backends. These may be revisited only after the single-GPU text path meets the success criteria.

---

## Model Compatibility Priority

The engine is designed first and foremost to load and run:

| Model | Role | Public source |
|-------|------|---------------|
| **Qwen4-35B-A3B** | Target model | Qwen technical reports, HuggingFace `config.json`, GGUF weight shards (`00001-of-00002`, `00002-of-00002`) |
| **DFlash2** | Speculative drafter | DFlash2 `model.safetensors`, public speculative decoding literature |

seppia additionally supports the Inkling-2-Mini family; that family is out of scope for the first engine and can be added later from its own public configuration.

To achieve this without copying seppia's source, your engine must:

- Parse the GGUF shards and safetensors files using public format specifications.
- Reconstruct Qwen4 architecture (layer count, hidden size, MoE expert count, attention heads, RoPE theta, RMSNorm, activation) from the public `config.json` and tensor shapes in the weight files.
- Implement Qwen4 forward pass (attention, MoE routing, expert GEMMs, MLP, embedding, LM head) with your own CUDA kernels.
- Implement DFlash2 forward pass from its weight tensor layout.
- Build a speculative decoding pipeline: DFlash2 proposes, Qwen4 verifies, accept/reject, checkpoint drafter state.
- Define your own KV cache format (you are not required to match seppia's `seal2`/`k8v4` bit layout).

Model weights themselves remain subject to their own licenses (Qwen license, DFlash2 license, etc.). Your engine code carries your own license.

---

## Speed Pillars (what makes an engine fast)

These are the techniques you will implement from scratch. They are public knowledge; your implementation will be original.

### 1. CUDA Graph Capture and Replay
Capture inference workloads (prefill and decode) into `cudaGraph_t` once, instantiate, and replay with `cudaGraphLaunch`. This removes per-step host launch overhead and keeps the GPU fed without CPU round-trips.

- Capture decode steps as a single graph.
- Capture speculative draft/verify cycles as a conditional graph.
- Use graph conditional nodes for accept/reject paths so the host does not intervene between rounds.

### 2. Paged KV Cache with Block Tables
Manage the KV cache in fixed-size physical blocks with an indirection (block table) per sequence.

- Allocate blocks on demand from a GPU memory pool.
- Map logical token positions to physical blocks via block tables.
- Support **reuse**: carry blocks forward across conversation turns instead of recomputing the prompt.
- Support **eviction**: free least-recently-used blocks when memory pressure rises.
- Stretch goal: spill evicted blocks to pinned host memory (and NVMe) so effective context can exceed VRAM.

### 3. Custom Quantized KV Format
Design your own bit-packed KV cache format (e.g., 2–4 bits per key/value element with per-block scaling).

- Write original encode/decode CUDA kernels.
- Trade a small amount of precision for much higher effective context length within the same VRAM.
- Reduce memory bandwidth pressure during attention.

### 4. Speculative Decoding with Original Drafters
Run a smaller draft model to propose multiple tokens, then verify them in parallel with the target model.

- Propose N tokens per round.
- Verify all N in a single target-model forward pass.
- Accept the longest correct prefix; discard the rest.
- Implement checkpoint/restore for drafter state so graphs remain stable across rounds.

### 5. L2 Cache Hints (Evict-First)
On GPUs that support it, set stream attributes to prefer L2 eviction-first for streaming KV cache loads, protecting the working set from being evicted by sequential memory accesses.

### 6. Pinned Host Memory for Prefill Staging
Pin page-locked host memory for prefill inputs and weight staging. Use `cudaHostRegister` / `cudaMallocHost` with a budget-aware allocator so the host-to-device copy path does not page-fault or thrash.

### 7. Tensor Core MMA Kernels
Write original CUDA kernels that use `mma.sync` PTX instructions for GEMM-heavy layers (attention projections, MLP, MoE experts).

- Use bf16/fp8/quantized accumulation as appropriate.
- Tile for shared memory and register blocking to maximize occupancy.
- Target persistent kernel residency where it reduces launch overhead.

### 8. Continuous Batching
Accept new requests while previous requests are still decoding. Batch together prefill chunks and decode steps across sequences to maximize GPU utilization and minimize bubbles.

### 9. Custom GPU Memory Allocator
Manage GPU virtual address space directly with `cuMemCreate` and VA reservation. Allocate large chunks once, sub-allocate from them, and avoid per-step `cudaMalloc` / `cudaFree`.

### 10. Telemetry and Fast-Path Guards
Instrument the engine to report at the end of every request:

- Graph capture status (decode/speculative)
- KV format and effective compression
- Tokens reused vs. newly computed
- Speculative acceptance rate
- Prefill/decode/total seconds
- Warnings when a fast path falls back to eager launch

### 11. Self-Measurement and Bounded Self-Adaptation (built-in RSI)

The engine observes, evaluates, and adapts its own runtime configuration
through a closed inner loop — no external tooling required for day-to-day
decisions.

- **Sense:** per-request and per-stage counters/timers (prefill, decode,
  verify, draft, verify), graph-capture state, KV format in use,
  acceptance-rate histogram, VRAM high-water, stall reasons. Exposed
  in-process, over HTTP (`/v1/selfmetrics`), and as periodic JSON snapshots
  appended to an engine-local ledger.
- **Evaluate:** a built-in gate evaluator runs a fixed-seed self-benchmark
  (canonical prompts, greedy decoding) and computes gates: correctness
  (output hashes on a fixed prompt set + KV round-trip), performance
  (throughput vs. stored baseline), speculative-acceptance floor. Gates are
  fail-closed: any gate failure blocks an adaptation.
- **Act (bounded):** an adaptive controller adjusts a whitelist of runtime
  knobs — speculative draft length, graph-capture set (batch/seq shapes), KV
  block size among pre-validated formats, L2 evict-first on/off, prefill
  chunk size, host-pin budget fraction — via explore/exploit under load.
  Every candidate change passes the gate evaluator before commit; on failure
  the engine rolls back to the last-known-good configuration automatically.
- **Audit:** the ledger is append-only and versioned; every configuration
  change records knobs, gate results, and outcome, so adaptations are
  reviewable and reversible.

Explicitly out of scope for in-engine RSI: rewriting or regenerating source
code, runtime kernel patching, and bypassing gates. Source-level improvement
remains a human, clean-room process (see Independence Boundary). The engine
adapts *configuration*, not code.

---

## Architecture

Your engine will have two sides separated by a thin FFI boundary:

### Rust Host Crate
Owns all CPU-side policy and orchestration:

- HTTP/SSE API server
- Request scheduler and continuous batcher
- Session state and conversation history
- KV cache block manager and allocator policy
- Speculative decoding state machine
- CUDA Graph capture driver (calls into FFI)
- L2 hint and pinned memory policy
- Telemetry collection and reporting

### C++ / CUDA Kernel Library (FFI target)
Owns all GPU-side math. Compiled with `nvcc`; linked as a shared library called from Rust.

- Paged attention kernels (original design)
- KV encode/decode kernels (your format)
- MoE and MLP GEMM kernels with Tensor Core MMA
- Speculative verify kernel
- Graph capture entry points (`cudaStreamCapture`, `cudaGraphLaunch`)
- Memory pool (`cuMemCreate` wrapper)

### FFI Boundary
Rust calls C functions that wrap CUDA driver/runtime calls. Rust never touches `CUstream`, `CUgraph`, or `CUdeviceptr` directly; it passes opaque handles.

### Two-Loop RSI Architecture

- **Inner loop (in-engine):** sense → evaluate → act on runtime knobs at
  request granularity, gated and rollback-able. Fast, local, self-contained.
- **Outer loop (external oracle):** `tools/rsi` in this repository imports the
  engine's metrics and ledger exports, validates release-level parity (parity
  targets, perplexity tolerance, acceptance floors) against the reference
  implementation, and records cross-machine baselines. Slow, authoritative,
  clean-room safe.

The engine must never treat its own inner-loop gates as sufficient for a
release; the outer loop is the release gate. The split keeps runtime
adaptation cheap and reversible while release decisions stay under external
review.

---

## Implementation Steps

### Step 1: Define the public specification
Write a design document that specifies:

- HTTP API endpoints and SSE streaming format
- KV cache block size and block table layout
- Your quantized KV bit-packing format (encode/decode spec)
- Speculative decoding protocol (propose, verify, accept, checkpoint)
- CUDA Graph shapes captured for prefill and decode
- Memory budgeting rules for pinned host memory and GPU VRAM
- Qwen4-35B-A3B architecture mapping from `config.json` to layer shapes
- DFlash2 drafter architecture mapping from `model.safetensors` tensor names to compute graph
- OpenAI-compatible endpoint set and SSE chunk shape (`data:` chunks, `data: [DONE]` sentinel)
- Generation-parameter semantics (temperature, top-p, top-k, penalties, stop sequences)
- Memory/OOM policy and maximum batch/sequence caps

This document is the source of truth. It must reference only public CUDA documentation, Qwen/DFlash2 public model docs, and published algorithms — not another engine's source.

### Step 2: Set up the repository and build system
- Initialize a Rust workspace with a host binary crate and a kernel FFI crate.
- Set up a CMake or Make project for the CUDA kernel library.
- Compile for your target GPU architectures (compute capability: RTX 3090 = 8.6, RTX 4090 = 8.9; add 9.0 for Hopper or 12.0 for RTX 50-series only if you target those).
- Add `cargo` + `nvcc` to CI with `clippy` and `ptxas` spill checking.

### Step 3: Implement the Rust host core
- HTTP server with SSE token streaming.
- JSON request/response types.
- Session manager: assign sequence IDs, track block tables, manage KV reuse.
- Continuous batcher: poll for new requests, form prefill and decode batches.
- Basic request lifecycle: prefill → decode → finish.
- Sampling pipeline: temperature, top-p/top-k, repetition penalties, stop sequences; deterministic seeding for reproducibility.

### Step 4: Build the CUDA kernel library (original)
Write kernels from the specification:

- Paged attention kernel using block tables.
- KV quantize/dequantize kernels for your format.
- GEMM kernels for attention projections and MLP using `mma.sync`.
- MoE routing and expert GEMM kernels.
- Speculative verify kernel that consumes draft proposals.

Compile each kernel and verify with `ptxas` that there are **zero spills** and **zero STL/LDL** in hot paths.

### Step 5: Create the FFI shim
Write C functions exposed to Rust:

- `stream_create`, `stream_destroy`
- `graph_capture_begin`, `graph_capture_end`, `graph_instantiate`, `graph_launch`
- `mem_alloc`, `mem_free`, `mem_get_handle`
- `stream_set_l2_evict_first`
- `host_pin`, `host_unpin`
- Kernel launch entry points taking opaque device pointers and stream handles

Rust calls these through `std::os::raw` types or `libc` equivalents.

### Step 6: Implement Qwen4 weight loading and model definition
- Write a GGUF reader that opens both Qwen4 shards and reads tensors.
- Parse `config.json` to reconstruct layer count, hidden size, expert count, attention heads, RoPE base.
- Extract the tokenizer from GGUF metadata (vocab, merges, special tokens) and wire chat-template rendering; the safetensors path uses the HF tokenizer definition.
- Write original CUDA dequant kernels for the quant types present in the shards (`UD-IQ4_XS` etc.). Quantization bit-layout details must come from public GGUF format documentation, never from another engine's source.
- Define Rust structs mapping Qwen4 layers to kernel launch parameters.
- Upload weights to GPU memory through your custom allocator.

### Step 7: Implement DFlash2 drafter loading
- Write a safetensors loader for `DFlash2/model.safetensors`.
- Reconstruct DFlash2 architecture from tensor names and shapes.
- Write original CUDA kernels for DFlash2 forward pass.
- Integrate drafter into the speculative pipeline as the proposal model.

### Step 8: Implement paged KV cache and block tables in Rust
- Block allocator: carve blocks from a pre-reserved GPU memory pool.
- Block table per sequence: map logical positions to physical block handles.
- Reuse logic: on turn N+1, check if blocks from turn N match the new prompt prefix; if so, extend instead of recompute.
- Eviction logic: LRU or LFU block eviction when the pool is full.

### Step 9: Implement speculative decoding in Rust
- Draft model interface: send prompts to DFlash2.
- Verify kernel launch: pack proposed tokens into a batch, run Qwen4 forward.
- Acceptance logic: greedy — keep the longest argmax-matching prefix; sampling — rejection sampling (Leviathan/Chen et al.) so the output distribution matches the target model exactly.
- Checkpoint/restore: save drafter hidden states before a round, restore if the round is rejected.

### Step 10: Add CUDA Graph capture
- Capture a decode graph for a fixed batch size and sequence length.
- Capture a speculative graph (draft → verify → conditional accept).
- Replay graphs on subsequent steps of the same shape.
- Fall back to eager launch if graph capture fails; log the fallback as a telemetry warning.

### Step 11: Add L2 hints and pinned memory
- On supported GPUs, call `cudaStreamSetAttribute` with evict-first policy on the KV cache streaming stream.
- Pin host memory for prefill inputs using a budget-aware allocator.
- Log `l2_hints=ON/OFF` and `prefill_pin=ON/OFF` in telemetry.

### Step 12: Implement structured telemetry and a metrics surface
At the end of every request, print a summary line with your own gate names:

```
[engine:perf] decode_graph=ON spec_graph=ON l2_hints=ON kv_format=qk3v2
reuse=extend reused=2048 prefilled=512 generated=256 accept=3.80/rnd
prefill=0.035s decode=0.720s ttft=0.040s total=0.755s
```

Track warnings when any fast path is disabled.

Also expose the same data programmatically, not just as log lines:

- An in-process metrics registry (counters, histograms, gauges) updated on
  every request.
- `GET /v1/selfmetrics` returning current metrics and gate state as JSON.
- Periodic JSON snapshots appended to the engine-local ledger (see Step 15).
- An export hook so `tools/rsi` can pull metrics without scraping logs.

### Step 13: Profile and tune
- Run `nsys` to check for GPU idle gaps and host synchronization stalls.
- Run `ncu` on attention and MoE kernels; target Tensor Core utilization.
- Adjust block size, grid size, and MMA tile dimensions based on `ncu` output.
- Verify `decode_graph` stays `ON` (no eager fallback) under load.
- Re-run the `tools/rsi` baseline comparison and the fixed-corpus perplexity gate after every tuning pass.

### Step 14: Harden and document
- Add unit tests for KV encode/decode round-trip.
- Add integration tests for speculative acceptance rate.
- Document the public API, the KV format, and the FFI contract.
- Add your own license header to every source file.

### Step 15: Built-in benchmark and gate evaluator

- Fixed-seed self-benchmark suite: canonical prompts, greedy decoding,
  recorded expected output hashes; KV encode/decode round-trip checks.
- Gate definitions, all fail-closed: correctness (hash match), performance
  (decode tok/s ≥ baseline × (1 − ε)), speculative-acceptance floor.
- Engine-local ledger: append-only JSONL (or SQLite) storing baselines, knob
  sets, gate results, and outcomes; versioned and exportable to `tools/rsi`.
- Startup auto-calibration: on boot, load the last-known-good knobs or run a
  quick self-benchmark to pick an initial set; log the gates.

### Step 16: Adaptive runtime controller

- Knob whitelist (runtime only): draft length, graph-capture set, KV block
  size among pre-validated formats, L2 evict-first on/off, prefill chunk
  size, host-pin budget fraction.
- Explore/exploit under live load (bandit or hill-climb); candidates gated by
  Step 15 before commit; automatic rollback to last-known-good on gate
  failure; full audit trail in the ledger.
- Nightly offline quality proxy: perplexity on a fixed mini-corpus within
  tolerance (too slow to gate every knob flip).

## Code Quality Rules

- **Never write godcode.** No god-object, god-file, or god-function. Every
  module owns exactly one responsibility; every function does one thing; keep
  files small enough to review in one sitting. When a module starts absorbing
  unrelated concerns, split it before adding features — a PR that grows a
  god-module is rejected and split.
- FFI shim functions stay thin and one-to-one with CUDA entry points; no
  business logic in the shim.
- Prefer composition and small structs over monolithic state bags.

## Legacy Coexistence

The existing C++ engine (`seppia`, served via `./run.sh`) remains the supported
default until this engine meets every Success Criterion on the reference
hardware. Until then:

- The Rust engine is developed additively in `engine/`; it never modifies the
  legacy server, `run.sh`, or the client's default endpoint.
- Client tooling may point at the Rust engine only via explicit opt-in
  (separate port or flag), never by default.
- Cutover happens only when all Success Criteria pass and a parity run against
  the legacy engine is recorded in `tools/rsi`.

---

## Independence Boundary

To keep this engine free of any existing engine's license:

- All source files are written by your team.
- No function body is translated from another codebase.
- No constant, magic number, or struct layout is copied from another implementation.
- Algorithm ideas (paged attention, FlashAttention tiling, speculative decoding, Tensor Core MMA) come from public papers and NVIDIA documentation.
- Model architecture details come from Qwen/DFlash2 public configuration and weight file shapes.
- In-engine self-adaptation changes runtime configuration only (knobs, caches, graphs); it never rewrites, regenerates, or patches source code.

If any team member has read another engine's source, they should not write the corresponding module in this engine. Use a clean-room specification process: one person writes the public spec from papers/docs; another person who has not seen the other source writes the code.

First-party tooling already in this repository (the `tools/rsi` measurement ledger, benchmark harnesses) is original work and may be reused as-is; the clean-room rule applies only to engine source and kernel code.

---

## Measurement & Parity

Before writing engine code, record baselines from the reference implementation on the same hardware using the first-party `tools/rsi` ledger: decode tokens/s, TTFT, speculative acceptance per round, and VRAM footprint per model/config. Gate every change against those baselines and on quality: perplexity on a fixed corpus must stay within a stated tolerance (e.g. ≤ 1% relative) of the reference, and speculative acceptance must stay above the floor in Success Criteria. Parity target for the first engine: at least 85% of reference decode throughput on the same GPU, or a documented architectural reason for the gap.

---

## Success Criteria

- The engine serves an OpenAI-compatible chat API with SSE streaming.
- The engine loads Qwen4-35B-A3B from the public GGUF shards and runs inference.
- The engine loads DFlash2 from `model.safetensors` and uses it for speculative decoding.
- Decode runs inside CUDA Graph replay for the majority of steps.
- KV cache reuse works across multi-turn conversations.
- Speculative acceptance rate is at least 2 tokens per round (median on chat workloads), with no workload below 1.2.
- Hot-path kernels pass `ptxas` with zero spills.
- Telemetry reports graph status, KV format, reuse, and timing on every request.
- All code carries your chosen license; no BSL or other third-party engine license applies.
- Perplexity on the fixed corpus is within the stated tolerance of the reference implementation.
- Decode throughput meets the parity target defined in Measurement & Parity on the reference GPU.
- The engine self-calibrates at startup and logs gates to its ledger.
- Adaptive knob changes are gated, audited, and rollback-able; no ungated runtime changes occur.
- The metrics surface (`/v1/selfmetrics`) and ledger export are queryable by external tooling (`tools/rsi`).

---

Next: populate the specification from Step 1, then begin Step 2.
