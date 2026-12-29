# qwen4-engine tests

## test_convert_scratch

Scheduler-level test for the `[TAG_CONVERT_SCRATCH]` mechanism in the llama.cpp
fork (`qwen4-engine/llama.cpp`, commit "cuda: enable convert-scratch
(pre-quantized MMVQ consumers) under GGML_CUDA_GRAPH_OPT=1"; snapshot patch:
`../patches/convert-scratch-graphopt.patch`).

What it guards: the RMS_NORM→MUL producer writes the activation's q8_1 rows
once, and every quantized matmul reading that activation consumes them via
`ggml_cuda_convert_lookup` instead of launching its own `quantize_q8_1` kernel.
The mechanism used to be disabled under `GGML_CUDA_GRAPH_OPT=1` (the shipping
serve default) because concurrent-stream reordering could move matmuls past a
node-range scratch end; the fix gives the scratch a whole-graph lifetime and
lets the producer write on any stream.

Graph under test (decode-shaped):

```
x [K=512, T=4] --rms_norm--> --mul(scale)--> cur
y1 = mul_mat(W1_q8_0 [K,N=256], cur)
y2 = mul_mat(W2_q8_0, cur)
```

Both matmuls must be served from the producer-written scratch.

### Build & run

```bash
./build.sh                        # g++ against qwen4-engine/llama.cpp/build/bin
./test_convert_scratch            # mechanism ON  (GGML_CUDA_GRAPH_OPT=1):
                                  #   expects counters onsite=0 scratch=2 + PASS
./test_convert_scratch --onsite   # GGML_CUDA_CONVERT_SCRATCH=0:
                                  #   expects counters onsite=2 scratch=0 + PASS
```

Both modes compare CUDA outputs against a CPU-backend run of the same graph
(tolerance 5e-2 rel-L2 covers activation q8 quantization). The engine's
`quant_stats:` lines are captured from stderr into
`/tmp/test_convert_scratch.stderr` and parsed for the assertions.

Needs a CUDA device with a few hundred MB free. The counters are cumulative
per process; the test parses the last `quant_stats:` line.

### Measuring the effect on the real model

In a dedicated GPU window (model needs ~22 GiB free), run the engine with
`GGML_CUDA_QUANT_STATS=1` (e.g. via `fullvram_serve.sh` env) and watch the
`quant_stats: onsite=N scratch=M` lines: `M` counts matmuls served from the
scratch (each one removes an onsite quantize launch), `N` the remaining
on-matmul quantizes. Note: counters advance on host-side dispatch (graph
capture / non-graph evals); pure CUDA-graph replays do not re-dispatch.