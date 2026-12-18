<p align="center">
  <img alt="sophia code — the vibe-coding terminal client" src="docs/assets/sophiacode.png" width="100%">
</p>

<p align="center">
  <img alt="seppia serving Qwen4-35B-A3B — 804 tok/s, 41 ms TTFT, 1M context" src="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.gif" width="100%">
</p>

[▶ Full-quality demo (mp4): seppia serving Qwen4-35B-A3B — 804 tok/s, 41 ms TTFT, 1M context](docs/assets/seppia-demo-qwen4-1m-804tps-41ms.mp4)

# njn

Local serving experiments around **Qwen4-35B-A3B** on a single RTX 4090: a
`llama.cpp`-fork engine (`qwen4-engine/`), standalone CUDA kernels, speculative
decoding, and the serving + measurement stack around them.

## Status

Current best decode: **227.6 tok/s** (MTP depth-3 speculative decoding, 8k
context, UD-IQ4_XS full VRAM offload). Plain baseline 151.8 tok/s decode /
7236 tok/s prefill; 128k context OOMs on a 24 GB card. Measurement protocol:
temp 0, seed 3407, 512 generated tokens, 1 warmup + 3 runs (median); claims
are position-matched A/Bs (identical-config cross-window spread is ±11%).

## Progress

### Engine & measurement
- Full-offload serving (`-ngl 999`, q8_0 KV) of the ~20 GB UD-IQ4_XS weights on
  24 GB; baseline matrix across context sizes (8k/32k measured; 128k OOMs).
- Position-matched A/B methodology: identical-config cross-window spread is
  ±11% and the within-window position gradient is +23%, so every claimed effect
  needed reversal tests; several "wins" turned out to be ordering artifacts.
- `scripts/test_and_recover.sh`, engine-floor windows, and a VRAM gate that
  only benchmarks when the card is genuinely free.

### Speculative decoding
- Native MTP depth sweep: d1 193.2 / d2 220.3 / d3 227.6 tok/s (1.50x plain).
- DFlash2 block-diffusion drafter, suffix-corpus grafting, and AIMD adaptive
  draft length were all measured under position-matched windows: noise or
  regression; the track was closed with the drafter-side upside bounded.

### CUDA kernels (`qwen4-engine/kernels/`)
- MoE layer-0 work: quant decoders (IQ4_XS / Q4_K / Q8_0) bit-exact vs ggml on
  all 768 real tensors; routing/swiglu math verified against captured
  llama.cpp tensors; `iq4_gemm` family up to 52.8 TF/s (double-buffered pipe2);
  tensor-core gate/up 2.03x at T=2048 (crossover ~T=64); a fused-MoE op
  integration measured net-negative at decode and was documented as such.
- `kernels/dense_gemm/`: fused fp-activation int8 GEMV (q8_1 quantize prologue
  + dp4a row kernel) — standalone for now; GPU correctness gate passed
  (rel-L2 3-8e-7 vs same-operand reference); 322-653 GB/s DRAM-streaming on
  decode shapes. Engine integration not started.

### llama.cpp fork (`qwen4-engine/llama.cpp`)
- **Convert-scratch integration**: activations are quantized to q8_1 once by
  their producer and shared by every quantized matmul that consumes them,
  instead of one quantize launch per matmul. Enabled under the shipping
  `GGML_CUDA_GRAPH_OPT=1` default (whole-graph scratch lifetime; the producer
  writes on whatever stream it runs). Verified both directions by a
  scheduler-level test (`qwen4-engine/tests/`); `GGML_CUDA_QUANT_STATS=1`
  exposes per-run onsite/served counters. Honest status: no measurable
  end-to-end decode-throughput gain observed so far — the deduplicated slice
  is small by analysis (a few percent of kernel time at most), and the
  counters exist to measure whether, and where, it fires on the real model.
- Spec-decode plumbing: MTP / dflash2 spec types, persistent suffix corpus,
  AIMD draft-length adaptation.

### Serving stack
- `run.sh` + `qwen4-engine/scripts/fullvram_serve.sh`: one-command serve
  (plain / mtp3 / df2 modes), VRAM gating, port lifecycle.
- Graph-concurrency knob (`GGML_CUDA_GRAPH_OPT=1`): measured +9.7% decode /
  +43% prefill.
- `tools/agentd.py` (OpenAI-compatible gateway + agent tool loop), `web/` UI,
  `rust/` TUI client.

## Layout

```
qwen4-engine/
  bench.sh              one-command baseline reproduction
  scripts/              harness: matrix runner, window scripts, VRAM gates
  prompts/              fixed chat + code prompt sets (8k / 32k / 128k)
  tests/                scheduler-level fork tests (see tests/README.md)
  kernels/moe/          MoE layer-0 kernel work
  kernels/dense_gemm/   fused fp-activation int8 GEMV
tools/                  agent gateway (agentd.py) + harness
web/                    web UI
rust/                   TUI client (sophia-rs)
run.sh                  serve entry point (start|stop|restart)
```

Large/regenerable artifacts are gitignored: the `llama.cpp` clone, model
weights, benchmark `logs/` + `profiles/`, kernel `weights/` + captured `ref/`
tensors, and compiled binaries.

## Reproduce

```bash
cd qwen4-engine
./bench.sh                          # baseline matrix (needs model + built llama.cpp)

cd kernels/dense_gemm && make      # fused GEMV: test + bench
./test_dense_gemm                  # GPU correctness gate
./test_dense_gemm --cpu-only       # quantizer sanity, no GPU needed

cd ../tests && ./build.sh && ./test_convert_scratch   # convert-scratch mechanism
```

## Environment (as measured)

- OS: Arch Linux (Omarchy), kernel `7.3.6-17-omarchy`
- CPU: Intel i9-13900F (32 threads), 62 GiB RAM
- GPU: NVIDIA RTX 4090, 24564 MiB, driver `620.85.02`, CUDA `13.5`
- `llama.cpp` commit `d525f61` (Release + CUDA, `GGML_CUDA=ON`,
  `CMAKE_CUDA_ARCHITECTURES=89`)

Full details in `qwen4-engine/results/env.txt`.

## Results (measured)

### Qwen4-35B-A3B UD-IQ4_XS on RTX 4090 — 8k context

`llama-cli`, temp 0, seed 3407, 512 generated tokens, 1 warmup + 3 runs
(median reported). `decode` = generation tok/s only (excludes load and
prefill); runs are gated on the GPU being free.

| mode | decode tok/s | prefill tok/s | decode vs plain |
|---|---:|---:|---:|
| plain | 151.8 | 7236.2 | 1.00x |
| MTP depth 1 | 193.2 | 6553.7 | 1.27x |
| MTP depth 2 | 220.3 | 6539.7 | 1.45x |
| MTP depth 3 | 227.6 | 6561.7 | 1.50x |

Raw: `qwen4-engine/results/iq4xs.c8192.*.json`. The 128k context OOMs on a
24 GB card (KV-cache alloc).