# Qwen4-35B-A3B llama.cpp baseline (RTX 4090)

**Status: partial / in-progress run (real measurements only).** No numbers invented; missing items are marked FAILED/BLOCKED with logs.
Goal + live performance/tuning scorecard: [`GOAL.md`](GOAL.md).

## Environment
- Date: 2026-12-16 (Wed)
- Host: Omarchy / Arch Linux (`Linux omarchy 7.3.6-17-omarchy x86_64`)
- CPU/RAM: Intel i9-13900F (32 threads) / 62GiB RAM
- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, power limit 450.00W, driver 620.85.02, CUDA UMD 13.5
- Toolchain: nvcc 13.5 (V13.5.37), gcc 16.2.1, cmake 4.5.1, nsys 2026.5.2.323-265239015215v0
- llama.cpp: `/home/oliverbob/repo/njn/qwen4-engine/llama.cpp` commit `d525f61eb8e29a431dcc4581c58bab40225d1fcb` (`2026-12-16 10:08:33 +0100`, clean)
- Build: `cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF && cmake --build llama.cpp/build -j 8`
- Full env: `results/env.txt`

## Models (existing copies reused, not re-downloaded)
- Main (used): `models/UD-IQ4_XS` -> `~/repo/sophia/Qwen4-35B-A3B/UD-IQ4_XS/` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + `-00002-of-00002.gguf`, ~30G total). GGUF arch `qwen4exp`, 41 blocks, MoE 256 experts / 8 used, hybrid recurrent(Gated DeltaNet)+full-attention, QSA/indexer, hyper-connections.
- Comparison (IQ3_XXS): **BLOCKED / download incomplete**. `~/repo/sophia/Qwen4-35B-A3B/UD-IQ3_XXS/` empty; HF cache incomplete fragments total 27.85/28.73 GB (97%) at last check (`/tmp/opencode/iq3_download.log`, PID 628144). Download had stalled earlier (stale lock) and was restarted.
- MTP sidecar GGUF: `~/repo/sophia/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (present).
- DFlash2 GGUF: `~/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (present, arch `dflash`). Safetensors sidecar also present at `models/DFlash2/`.

## Reproduce
```bash
cd /home/oliverbob/repo/njn/qwen4-engine
./bench.sh all          # builds (if needed) + records env + runs matrix (see notes below)
# raw logs: ./logs/   profiles: ./profiles/   machine-readable: ./results/
```
Notes: `bench.sh` was staged but the full matrix was executed manually in parts due to GPU contention / OOM / download stall; raw logs for the numbers below are kept in `logs/` and `profiles/`.

## Plain baseline (IQ4_XS, full GPU offload)
Command shape (llama-bench):
```bash
./llama.cpp/build/bin/llama-bench -m models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -p <PP> -n 512 -ngl 999 -t 8 -b 2048 -ub 512 -fa 1 --load-mode mmap -r 3 --no-warmup -o jsonl
```
Raw: `logs/iq4xs.plain.pp8192.tg512.jsonl`, `logs/iq4xs.plain.pp32768.tg512.jsonl`, `logs/iq4xs.plain.pp131072.tg512.jsonl`.

| prompt tokens (pp) | gen tokens | prefill tok/s (avg ± std, n=3) | decode tok/s (avg ± std, n=3) | prompt eval time avg ms (TTFT-pre
fill proxy) | status |
|---:|---:|---:|---:|---:|---|
| 8192 | 512 | 2380.50 ± 87.32 | 147.85 ± 0.89 | 3444.4 | OK |
| 32768 | 512 | 3149.46 ± 385.05 | 150.80 ± 0.10 | 10507.8 | OK |
| 131072 | 512 | n/a | n/a | n/a | **FAILED: OOM** |

128k failure (exact, from `logs/iq4xs.plain.pp131072.tg512.jsonl`):
`ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2560.00 MiB on device 0: cudaMalloc failed: out of memory` / `failed to allocate buffer for kv cache` / `failed to create context`.

VRAM note (observed during runs): GPU became free at ~2542 MiB used before load; full model+KV load uses ~all 24GB for 32k context (32k ran); 128k KV cache allocation (+2560 MiB) OOM'd on RTX 4090 24564 MiB.

## Speculative decoding (IQ4_XS)
### MTP (`--spec-type draft-mtp`, same model as drafter/target mode used by llama.cpp MTP)
32k prompt, 256 gen, 1 warmup + 3 runs (median of runs 1-3). Raw: `logs/iq4xs.mtp.c32768.d{1,2,3}.run{1,2,3}.log`, summary `results/mtp_32k.json`.

| draft_n_max | median decode tok/s | warmup decode tok/s | acceptance (verbose sample, 8k prompt, n=128) | raw acceptance log |
|---:|---:|---:|---:|---|
| 1 | 175.6 | 124.5 | 0.82609 (57/69), mean len 1.83 | `logs/mtp_d1_verbose.log` |
| 2 | 201.7 | 193.1 | 0.76000 (76/100), mean len 2.52 | `logs/mtp_d2_verbose.log` |
| 3 | 202.6 | 173.3 | 0.67200 (84/125), mean len 3.00 | `logs/mtp_d3_verbose.log` |

Commands (representative):
```bash
./llama.cpp/build/bin/llama-cli -m models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -t 8 -c 32768 -n 256 --temp 0 --seed 3407 \
  -p "$(cat prompts/long_32k.txt)" --single-turn --no-display-prompt \
  --spec-type draft-mtp --spec-draft-n-max <1|2|3>
```

### DFlash2 (GGUF drafter)
Drafter: `~/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (GGUF, arch `dflash`).
Smoke/measure (8k ctx, n=128, verbose): **218.7 t/s generation** (compact line), acceptance **0.32222 (87/270), mean len 3.17**. Raw: `logs/dflash2_verbose.log`, `logs/dflash2_smoke.log`.

Command:
```bash
./llama.cpp/build/bin/llama-cli -m models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -t 8 -c 8192 -n 128 --temp 0 --seed 3407 \
  -p "Write a Python function to reverse a string." --single-turn --no-display-prompt \
  --spec-type draft-dflash2 --spec-draft-n-max 8 \
  -md ~/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf -v
```
Status: **PARTIAL** (one measured run; not full 3-run/3-context matrix; 32k/128k DFlash2 not measured).

Provenance (verified 2026-12-17, `scripts/verify_drafter_provenance.py`): all 81 tensors of
`~/repo/sophia/Qwen4-35B-A3B/DFlash2/model.safetensors` — the checkpoint seppia loads via
`--drafter-path` — match this GGUF: norms bit-exact (rel-L2 0.0), Q8_0 tensors rel-L2 median 0.0054 /
max 0.0068 = quantization noise. The conversion keeps byte order and transposes declared shapes
(HF `(out,in)` -> GGUF `(in,out)`). So njn's df2 drafter and seppia's drafter are the same weights;
differences are the quant container (Q8_0 GGUF vs seppia's load-time `draft=int8` requant), draft
count (n-max 4 vs 7), and seppia's suffix-corpus graft, which njn lacks.
(Superseded 2026-12-17: njn later added --spec-corpus and tested the graft in
windows 6-7; position-matched effect +0.8-1.0% = noise. See GOAL.md log and
RESEARCH_REVIEW.md.)

## MoE cache
`llama-cli --help` confirms: `--moe-cache-mib` = "GPU cache size in MiB for the MoE experts kept in the CPU" (and `--moe-cache-cpu-share`). With `-ngl 999` (all layers on GPU) a 512 MiB cache run completed but produced no MoE-cache allocation/log line in output (`logs/moe_cache_512.log`, no "moe"/"cache" matches). A proper sweep requires partial CPU offload (`-ncmoe`/reduced ngl) to be meaningful; **not completed as a valid offload-cache comparison**.

## Nsight Systems profile (plain, IQ4_XS, 8k prompt, n=128)
Profile: `profiles/iq4xs.c8192.plain.nsys-rep` (nsys 2026.5.2, `--trace=cuda,nvtx,osrt`).
Stats: `profiles/iq4xs.c8192.plain.stats.txt`.

Top GPU kernels by time (cuda_gpu_kern_sum, from nsys):
| % time | total ms | instances | avg us | kernel (abbrev) |
|---:|---:|---:|---:|---|
| 13.9% | 92.96 | 17 | 5468.0 | `mul_mat_q` (IQ4_XS/ggml_type=23, mmq) |
| 9.4% | 62.63 | 170 | 368.4 | `topk_moe_cuda<(int)128,bool>` (MoE expert selection) |
| 7.5% | 50.39 | 78 | 646.0 | `mul_mat_vec_q_moe` (IQ4_XS, type=23) |
| 3.7% | 24.91 | 4 | 6227.5 | `flash_attn_ext_f16` (QSA/full-attn) |
| 3.2% | 21.14 | 624 | 33.9 | `quantize_mmq_q8_1` (activation quant for mmq) |
| 2.2% | 14.73 | 1913 | 7.7 | `rms_norm_f32` |
| 1.9% | 12.71 | 2304 | 5.5 | `cpy_scalar` (dtype/contiguity copies) |
| 1.9% | 12.69 | 140 | 90.7 | `lightning_indexer_kernel_tile` (QSA indexer) |
| 1.2% | 8.15 | 312 | 26.1 | `add_f32` |
| 1.1% | 7.48 | 103 | 72.6 | `rms_norm_mul_rope` |
| 1.0% | 6.93 | 624 | 11.1 | `unary_gated_op_kernel<op_silu>` (SwiGLU/gate) |
| 0.9% | 5.92 | 666 | 8.9 | `mul_mat_vec_f` |
| 0.8% | 5.21 | 1430 | 3.6 | `k_bin_bcast` |
| 0.8% | 5.16 | 78 | 66.1 | `mul_mat_vec_q_moe` (type=12) |
| 0.8% | 5.15 | 140 | 36.8 | `top_k_rows_grouped_kernel<float>` |
| 0.6% | 4.22 | 2631 | 1.6 | `scale_f32` |
| 0.6% | 4.19 | 330 | 12.7 | `rms_norm_mul_rope` (other shape) |
| 0.5% | 3.42 | 547 | 6.2 | `cpy_scalar` (small) |
| 0.5% | 3.18 | 140 | 22.7 | `top_k_rows_grouped_kernel<__half>` |
| 0.5% | 3.17 | 546 | 5.8 | `quantize_mmq_q8_1` (variant) |
| 0.4% | 2.82 | 140 | 20.2 | `lightning_indexer_kernel_tile` (other) |

GPU memops (cuda_gpu_mem_time_sum):
- HtoD: 99.3% of memop time, 1,865,322,230 ns total, 2241 copies (avg 832 us, max 42.1 ms) — dominant memop cost.
- DtoH: 0.6% (11.26 ms, 267). Memset 0.1%. DtoD ~0%.

## Top 3 bottlenecks (profiler-backed) and what kernel to write first

1. **MoE weight/activation matmul path dominates GPU time (mmq + moe-vec kernels).** Evidence: `mul_mat_q` (IQ4_XS type=23) is #1 at 13.9% (92.96 ms), `mul_mat_vec_q_moe` (type=23) #3 at 7.5% (50.39 ms) plus another 0.8% (type=12) = ~22.2% in just these MoE/matmul kernels; plus `quantize_mmq_q8_1` 3.2%+0.5% for mmq activation quantization overhead. This is the main decode compute cost for this MoE model.
   - **Kernel to write first:** a fused/better-tuned **MoE grouped GEMV/GEMM for IQ4_XS (ggml_type=23) on sm89** (the `mul_mat_vec_q_moe` / `mul_mat_q` mmq path), reducing dequant/quant overhead and improving memory throughput for the 8-active-experts pattern. Fuse activation quant (`quantize_mmq_q8_1`) into the matmul where possible.

2. **MoE routing / expert selection overhead is unusually high (`topk_moe_cuda` 9.4%).** Evidence: `topk_moe_cuda<(int)128,bool>` is #2 overall at 9.4% (62.63 ms, 170 instances) — more than flash-attn and comparable to the main matmul. For 256 experts/8 active this is a hot per-token routing cost.
   - **Kernel to write first:** a specialized **fused top-k + softmax + expert-index pack kernel for (n_expert=256, k=8)** (single-pass small-radix/warp-select), avoiding generic top-k overhead.

3. **Host->Device memcpy dominates memop time (99.3% of mem time, 1.87s cumulative) / copy overhead visible.** Evidence: cuda_gpu_mem_time_sum shows HtoD 1,865 ms total (2241 copies, avg 0.83 ms, max 42.1 ms). Also `cpy_scalar` kernels appear in kernel time (1.9% + 0.5%). This indicates substantial CPU->GPU traffic (weights/activations/metadata movement) during this run.
   - **Kernel to write first:** not a single "kernel" but an **engine-side zero-copy / persistent-buffer path**: keep MoE/expert scratch and recurrent-state tensors resident, eliminate per-step HtoD copies (fuse/alias `cpy_scalar` paths). If coding a kernel: a fused **f32->f16/bf16 + layout-pack copy** to cut the largest HtoD/cpy_scalar instances.

(Also notable: QSA/indexer + flash-attn are present but smaller than MoE in this plain 8k decode/profile: `flash_attn_ext_f16` 3.7%, `lightning_indexer_kernel_tile` 1.9%+0.4%, `top_k_rows_grouped` 0.8%+0.5%. Gated DeltaNet/SSM shows as `gated_delta_net_cuda` 0.2% in this captured window / small.)

## DFlash2 / MTP / n-gram
- MTP supported and measured (see table). Best measured here: d2/d3 ~202 tok/s vs plain ~151 tok/s at 32k tg (different run mode; plain from llama-bench, MTP from llama-cli). Acceptance measured.
- DFlash2 GGUF drafter loads and runs (`draft-dflash2` accepted by build); measured 218.7 t/s, acceptance 0.322 (1 run, 8k, n=128). Not fully matrixed.
- n-gram: not benchmarked.

## Quality eval (20 coding problems, both quants)
**NOT RUN.** IQ3_XXS download incomplete; harness/sandboxed runner not executed. No quality numbers.

## TEST LADDER (requested)
- Step 1 done: tiny random `qwen4exp` GGUF (4 layers, MoE+GatedDeltaNet+QSA+HC) generated (`scripts/make_tiny_qwen4.py`) and loads+generates on CPU (`logs/tiny_qwen4_test.log` equivalent; manual run OK).
- Steps 2-4 (layers 0-3 of UD-IQ4_XS, compare to reference, all 40 layers, `--max-layers` loader option): **BLOCKED by task constraint / underspec**. `llama-cli` has no `--max-layers`; adding it requires modifying `llama.cpp` source (original task forbids source changes). "Reference" and "tiny-random-qwen4-moe" source were not specified. No layer-output max-error / peak-VRAM ladder numbers produced.

## Files of interest
- `bench.sh` - benchmark entrypoint
- `scripts/run_bench.py` - per-run executor/parser
- `scripts/run_bench_matrix.sh` - matrix runner used
- `results/env.txt` - environment
- `results/mtp_32k.json` - MTP summary
- `profiles/iq4xs.c8192.plain.nsys-rep` / `.stats.txt` - nsys profile + stats
- `logs/` - raw logs (including OOM and acceptance logs)

---

## TASK (recorded 2026-12-16): Build MoE CUDA kernel for Qwen4-35B-A3B (RTX 4090)

**GOAL**: A standalone CUDA C++ kernel that runs one MoE layer from UD-IQ4_XS, matches the reference output, and is faster than llama.cpp on the same layer.

**RULES**
- Work in `./qwen4-engine/kernels/moe`.
- Do not read or copy seppia or Sophia source code.
- You may read `llama.cpp/ggml` (MIT). Keep its license notice on any code you reuse.
- Never invent numbers, tensor names, shapes or types. Read them from the GGUF file and the llama.cpp graph.
- Never edit tests, tolerances or benchmarks to get a better score.
- Ask before installing system packages or changing drivers.

**STEPS**
1. Inspect: list layer 0's router, expert and shared-expert tensors with shapes and quant types. Write down the exact math, including how routing weights are normalized.
2. Reference: write a slow, clear version. Capture real layer inputs and outputs from llama.cpp and confirm that it matches.
3. Unpack: write GPU decoding for each quant type found. Test it against ggml's CPU dequantize on every expert in the layer.
4. Kernel: route on the GPU (top 8 plus shared), group tokens by expert, run all active experts without CPU round trips, and write the weighted sum. No allocations inside the timed path.
5. Optimize: profile, change one thing, re-measure. Try Tensor Cores for large batches and a separate path for 1-8 tokens.

**TESTS**
- Batch sizes: 1, 2, 4, 8, 64, 512, 2048.
- Include uneven routing, such as all tokens choosing one expert.
- State the error tolerance before the first optimized run.

**BENCHMARK**
- Same inputs, same GPU power limit, warmup, median of 10 runs.
- Report time per layer, tokens/s, peak VRAM and speedup over llama.cpp for each batch size.

**STOP**
- After 20 optimization attempts, or once the last 5 gain under 3%.

**DELIVERABLES**
- Kernel source, tests, bench.sh, and KERNEL.md with results and a log of every attempt, including failures.

**Status:** recorded; following now (starting at Step 1 inspect).

## 8k plain vs MTP — clean rerun via test-and-recover (2026-12-16)

Rerun with `scripts/test_and_recover.sh` (stops seppia, frees GPU, benchmarks,
auto-restarts seppia). 8k context, 1 warmup + 3 runs, median, temp 0, seed 3407,
512 generated tokens. `decode` = generation-only tok/s (excludes model load and
prefill); `prefill` = prompt-processing tok/s. All runs rc=0.

| mode | decode tok/s (median) | prefill tok/s | speedup vs plain |
|---|---:|---:|---:|
| plain      | 151.8 | 7236 | 1.00x |
| MTP d1     | 193.2 | 6554 | 1.27x |
| MTP d2     | 220.3 | 6540 | 1.45x |
| MTP d3     | 227.6 | 6562 | 1.50x |

Raw: `results/iq4xs.c8192.{plain,mtp.d1,mtp.d2,mtp.d3}.json`,
`logs/test_and_recover.20261216-192050.log`. MTP d3 gives +50% decode over plain.
(The `iq4xs.chat.c8192.plain.json.stale-failed` file is an older failed attempt,
not part of this run.)

## 32k rerun via test-and-recover — FAILED, OOM (2026-12-16 19:47)

`test_and_recover.sh` -> `rerun_plain_mtp.sh 32768`: the gate passed at
**2615 MiB used**, then llama-server died 2.07s into load on the **640 MiB
KV-cache alloc** (`logs/iq4xs.c32768.plain.server.log`:
`cudaMalloc failed: out of memory` / `failed to allocate buffer for kv cache`).

Root cause: the flat "used <= 4000 MiB" gate does not model actual VRAM need.
Bounds from the two runs: weights+compute buffers are in (21309, 21949] MiB
(32k failed with 21949 free; 8k succeeded with 22010 free and ~160 MiB KV),
so 32k needs 21949-22589 MiB **free** depending on the exact weight footprint.
The 8k run passed at 2554 MiB used only because its KV is ~4x smaller. Main
contributor to the ~2.2 GB of desktop-held VRAM: an `sdxs` uvicorn GPU job
(started 19:19, 1628 MiB) plus wan2gp (398 MiB), chromium, zed.

Fix applied: `rerun_plain_mtp.sh` now gates on **free MiB vs a ctx-dependent
requirement** (22000 for ctx<=8192, 22700 for ctx>8192; `BENCH_FREE_NEEDED`
override), lists VRAM-holding processes on failure, and `bench.sh`'s idle check
uses the same math. `test_and_recover.sh` recovery wait raised 300s->900s
(observed cold seppia loads exceed 5 min).

32k numbers: **not produced yet** — rerun pending GPU headroom (see attempt log).

## Interactive chat server on the shared GPU (2026-12-16)

Persistent `llama-server` on :8081 (systemd user unit `qwen4-chat`, script
`scripts/smoke_infer.sh` + `scripts/smoke_infer.py`) coexisting with seppia
(~13 GB VRAM): `--cpu-moe` (16.8 GiB routed experts in system RAM) +
`-ot per_layer_token_embd=CPU` (10.7 GiB PLE table in RAM; mmap, so it is
page-cache sensitive — unexplained 2x swings tracked host RAM pressure).

`llama.cpp/scripts/moe-cache-tune.py` sweep (2 cache sizes x 3 cpu-shares,
its own long-prompt workload):

| cache MiB | share 0 | share 0.5 | share 0.95 | hit rate (share 0) |
|---|---|---|---|---|
| 1664 (10% of experts) | 46.5 | 48.3 | 61.0 | 78% |
| 4544 | **92.7** | 85.2 | 79.9 | 94% |

Machine constants it fit: uploads 7.5 GiB/s (PCIe4), CPU expert reads
23.4 GiB/s, non-expert "rest" 6.54 ms/token. share 0 wins on PCIe4+DDR5
(matches gshell.dev's finding); recommendation `--moe-cache-mib 4096
--moe-cache-cpu-share 0` -> 90.7 t/s predicted.

A/B on the standard 256-tok prompt (temp 0.7, seed 3407, cache_prompt off):

| config | tok/s |
|---|---|
| no cache, no spec (baseline) | 32.3 |
| cache 3072 + MTP d3 | 49.9-56.0 |
| cache 4096 + MTP d3 | 64.0-68.0 |
| **cache 4096, no spec (running)** | **76.4-88.3** |

MTP becomes a net loss once the expert cache is big: every verify pass
processes ~4 tokens -> ~4x expert slots -> more cache misses/uploads per
pass, and the draft head adds GPU work on a contended card. Final:
32.3 -> ~76-92 tok/s (2.4-2.9x) from config alone.

VRAM: ~0.8 GiB free with cache 4096 alongside seppia (13 GB, stable all
session) + ~2.4 GB other jobs. If seppia grows toward its 16 GB budget,
drop to `--moe-cache-mib 3072` (~78 t/s predicted) or stop it.

## Parity window vs live seppia (2026-12-16 23:07, dedicated)

`scripts/parity_window.sh`: same machine, same day, identical workload —
5 prompts (`prompts/parity_prompts.txt`), temp 0, max 256 tokens, OpenAI SSE
with usage-based token counts; TTFT = first SSE delta. Phase A probed seppia
live on :8003; phase B stopped seppia + sdxs-api for a dedicated njn window
(llama-server :8085, -ngl 999, jinja template, 1 slot); phase D restored
both. Raw: `logs/parity_window.20261216-230755.{log,summary}`.

| config | decode median tok/s | TTFT med ms | all 5 (p1..p5) |
|---|---:|---:|---|
| seppia (seal2 KV + DFlash2 int8 + embed-host, live) | 177.1 | 37.0 | 146.4, 228.0, 176.0, 322.9, 177.1 |
| njn MTP d3 | **181.7** | 100.8 | 174.2, 182.2, 181.7, 236.7, 148.1 |
| njn DFlash2 + KV q8_0 (target+draft) | 164.5 | 104.0 | 133.1, 203.6, 164.5, 273.9, 134.8 |
| njn DFlash2 + poll 100 ms | 160.1 | 104.4 | 154.5, 201.7, 160.1, 215.6, 139.3 |
| njn DFlash2, f16 KV | 155.6 | 105.2 | 148.2, 197.2, 155.6, 207.7, 135.1 |
| njn plain, f16 | 146.4 | 92.1 | 146.4, 147.6, 144.8, 146.8, 146.0 |
| njn DFlash2 + KV q8_0 (target only) | 144.8 | 103.8 | 106.5, 173.0, 144.8, 269.4, 114.6 |

Findings:

- **Short-prompt decode is at parity**: MTP d3 median 181.7 vs seppia 177.1
  tok/s (n=5). seppia wins 3/5 prompts and the mean (210.1 vs 184.6) — its
  two fast prompts (228/323 tok/s) look like suffix-cache hits; our numbers
  are uniform (148-237).
- **TTFT is seppia's real edge**: 37 ms vs our 92-105 ms (~2.7x). Their
  embed-host/prefix path vs our llama-server request handling + jinja
  template + slot scheduling on top of a ~10 ms prefill for 60-76 tok.
- **KV quant**: q8_0 on the target KV alone *hurt* DFlash2 (144.8 vs 155.6
  f16); quantizing the draft KV too recovered it to 164.5 — the best DFlash2
  variant, consistent with seppia's `draft=int8`. Still below MTP d3.
- Draft poll interval 100 ms: small win (160.1 vs 155.6).
- seppia's absolutes here are far below its published 557-1032 tok/s: those
  come from the llm-serving-bench domain suite with long outputs. This window
  is 256-token bursts where per-request overhead dominates — different regime,
  not a contradiction.
- All 256 seppia tokens streamed as `reasoning_content` (0 content deltas) —
  thinking mode never closed inside the budget.
- Caveats: n=5 prompts; seppia phase A ran while sdxs-api was still up
  (stopped for phase B). Earlier f8_e4m3 KV attempts never loaded
  (`logs/bench_window.20261216-223821.log`: all f8 KV configs failed context
  creation); q8_0 KV loads fine.

## Q4_K output-head repack — ABBA window (2026-12-17 15:44, dedicated)

Hypothesis (from the 15:26 deep-dive): `output.weight` Q6_K→Q4_K cuts the
~17%-of-decode-time head by 31% of bytes → +3-5% decode if bandwidth-bound.
Design: `scripts/ab_head_window.sh` — ABBA (orig1, q4k1, q4k2, orig2) cancels
first-order drift; 20-prompt agent suite, 256 tok, champion config; GPU smoke
gate before the suites.

| suite | decode median (tok/s) | MTP acceptance | TTFT median |
|---|---:|---|---|
| orig1 | 199.2 | 0.52-0.59 | 120 ms |
| q4k1 | 89.1 | 0.00000 (mean len 1.00) | 90 ms |
| q4k2 | 88.1 | 0.00000 | 89 ms |
| orig2 | 221.2 | 0.42-0.50 | 96 ms |

(q4k1 median 89.1; orig1 row above.) Paired per-prompt ratio (q4k/orig):
median 0.423 → **-57.7%**. Within-window drift: orig +11.5% (matches the
documented position gradient), q4k -0.6% — ABBA did its job; the regression is
real and far above the ±11% noise band.

Mechanism: the repacked model is *degraded*, not just slower. The smoke gen
(plain llama-cli, no spec) is a run of `/` characters with no prose — the
rc-only gate passed it (the "eyeball coherence" step never happened; the gate
now counts alpha chars in the generation). Suite probes: 256/256 reasoning
deltas, 0 content, on all 20 prompts ×2. The MTP drafter can't match the
degenerate target → 0% acceptance → every round pays draft+verify for 1 token
→ 88 tok/s, *below* the 143.9 plain floor (pure spec overhead on a broken
target). TTFT unaffected (prefill path fine).

Verdict: **head-bytes lever CLOSED at Q4_K.** The head kernel already runs at
~92% of peak bandwidth; the only remaining variant is a draft-side-only
low-precision head (output-neutral by construction, ~3-4% ceiling, needs
separate head copy + draft-graph routing) — low EV, and today's result says
head quality is fragile. The Q4KHEAD model dir (19 GB) is kept for
post-mortem; safe to delete.

Artifacts: `logs/ab_head_window.20261217-154405.{log,summary,smoke.log,*.server.log}`.
Script bug fixed: the built-in summary grouped labels as "orig1"/"q4k1"
(`split("-")[0]` keeps the suite digit) and printed nothing; numbers above are
recomputed from the `.summary` jsonl.
