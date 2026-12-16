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

## Layout

```
qwen4-engine/
  RESULTS.md            baseline benchmarks + environment + bottleneck analysis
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
