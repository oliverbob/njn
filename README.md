# njn

Experiments around **Qwen4-35B-A3B** on a single RTX 4090. Two workstreams live
under `qwen4-engine/`:

1. **Baseline** — measure `llama.cpp` (speed / quality / bottlenecks) for the
   `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` quant, with MTP / DFlash2
   speculative decoding. Results and raw logs: `qwen4-engine/RESULTS.md`.
2. **MoE CUDA kernel** — a standalone kernel that runs one MoE layer (layer 0)
   from `UD-IQ4_XS`, matches the `llama.cpp` reference output, and aims to beat
   it on the same layer. Design, findings, results and attempt log:
   `qwen4-engine/kernels/moe/KERNEL.md`.

## Goal

Match seppia's recommended single-RTX-4090 serving config for this model —
DFlash2 drafter + compressed KV + host-mapped PLE table + thinking
guardrails (their published 4090 numbers: 557-1032 tok/s by domain, 804
tok/s live-chat demo, 19.9 GiB VRAM). Goal statement, scoreboard, lever
decomposition, measurement protocol, and the running performance/tuning log:
[`qwen4-engine/GOAL.md`](qwen4-engine/GOAL.md). Current best here: 227.6
tok/s (llama.cpp MTP d3) — the gap is tracked lever by lever.

## Layout

```
qwen4-engine/
  RESULTS.md            baseline benchmarks + environment + bottleneck analysis
  GOAL.md               seppia-match goal + scoreboard + performance/tuning log
  bench.sh              one-command baseline reproduction (see notes in RESULTS.md)
  scripts/              baseline harness (run_bench.py, matrix runner, env recorder)
  prompts/              fixed chat + code prompt sets (8k / 32k / 128k)
  kernels/moe/          MoE CUDA kernel work (see kernels/moe/KERNEL.md)
    capture_ref.cpp     dumps real layer-0 MoE tensors from llama.cpp
    extract_weights.py  dumps layer-0 GGUF tensors to raw bins + meta.json
    dequant.hpp         IQ4_XS / Q4_K / Q8_0 decoders (ported from ggml, MIT)
    verify_math.py      confirms routing math against captured tensors
    explore_layout.py   determines the expert-weight byte layout
    KERNEL.md           kernel design, results, attempt log  <-- start here
```

Large / regenerable artifacts are gitignored: the `llama.cpp` clone, model
weights, benchmark `logs/` + `profiles/`, extracted kernel `weights/`, captured
`ref/` tensors, and compiled binaries.

## Reproduce

Baseline (needs the model + a built `llama.cpp`; see `RESULTS.md` for the exact
build and env):

```bash
cd qwen4-engine
./bench.sh            # records env, runs the matrix, writes results/
```

MoE kernel (see `kernels/moe/KERNEL.md`):

```bash
cd qwen4-engine/kernels/moe
./build.sh                          # builds capture_ref against local llama.cpp
./extract_weights.py               # dump layer-0 weights to weights/
./capture_ref -m <model.gguf> ...  # capture real layer-0 tensors to ref/
python3 verify_math.py             # confirm routing math vs captured tensors
python3 explore_layout.py          # confirm expert-weight byte layout
```

## Environment (as measured)

- OS: Arch Linux (Omarchy), kernel `7.3.6-17-omarchy`
- CPU: Intel i9-13900F (32 threads), 62 GiB RAM
- GPU: NVIDIA RTX 4090, 24564 MiB, driver `620.85.02`, CUDA `13.5`
- `llama.cpp` commit `d525f61eb8e29a431dcc4581c58bab40225d1fcb` (Release + CUDA,
  `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=89`)

Full details in `qwen4-engine/results/env.txt` and `RESULTS.md`.

## Results (measured)

### Qwen4-35B-A3B UD-IQ4_XS on RTX 4090 — 8k context

`llama-cli`, temp 0, seed 3407, 512 generated tokens, 1 warmup + 3 runs (median
reported). `decode` = generation tok/s only (excludes model load and prefill);
`prefill` = prompt-processing tok/s. Produced by `scripts/test_and_recover.sh`
(stop seppia → benchmark on the free GPU → auto-restart seppia).

| mode | decode tok/s | prefill tok/s | decode vs plain |
|---|---:|---:|---:|
| plain | 151.8 | 7236.2 | 1.00x |
| MTP depth 1 | 193.2 | 6553.7 | 1.27x |
| MTP depth 2 | 220.3 | 6539.7 | 1.45x |
| MTP depth 3 | 227.6 | 6561.7 | 1.50x |

Raw: `qwen4-engine/results/iq4xs.c8192.*.json`; logs:
`qwen4-engine/logs/test_and_recover.*.log`. The 128k context OOMs on a 24 GB
card (KV-cache alloc); the fuller baseline matrix (llama-bench, 8k/32k/128k) is
in `qwen4-engine/RESULTS.md`.

### MoE CUDA kernel (in progress)

- Layer-0 MoE math verified against captured llama.cpp tensors (router softmax,
  top-8, normalized weights, swiglu, shared-expert gate, final add).
- Quant decoders (IQ4_XS / Q4_K / Q8_0) are **bit-exact vs ggml** on all 256
  real layer-0 experts + shared (768/768 tensors, max abs diff 0).
- Reference = full-float; tolerance fixed at **rel-L2 < 5e-3** before any
  optimized run (see `kernels/moe/KERNEL.md`).
- The CUDA kernel itself is not written yet.
