<p align="center">
  <img alt="sophia code — the vibe-coding terminal client" src="docs/assets/sophiacode.png" width="100%">
</p>

<p align="center">
  <img alt="sophia harness — the web workspace: chat, agent and live terminal" src="docs/assets/sophiaharness.png" width="100%">
</p>



# njn

Local serving experiments around **Qwen4-35B-A3B** on a single RTX 4090: a
`llama.cpp`-fork engine (`qwen4-engine/`), standalone CUDA kernels, speculative
decoding, and the serving + measurement stack around them.

## Engine licensing, other GPUs, and funding

- **`./run.sh --seppia`** runs the vendored seppia engine, which carries its
  own license (`engines/seppia/LICENSE`) separate from this repo's.
- **Other cards**: we are looking for ways to optimize this stack beyond the
  4090. Profiles, bugs and kernel work for other GPUs are welcome.
- **Roadmap**: QEngine and Strata custom integrations and optimizations are
  planned next.
- **Funding**: this work is compute-bound and we are seeking funding for
  compute-multiplier research. If it saves you time, or you want to see it go
  faster: buy me a coffee — or a lot of GPU hours — at
  <https://paypal.me/oblsystems>.

## What is Sophia?

`sophia` is the client stack around the engine — a local **agent + chat
workspace** for the model — with two frontends over one shared agent runtime:

- **TUI** — the `sophia` command (`sophia-rs`, from `rust/sophia-cli`), a
  terminal client; `/agent on` switches to tool-using agent mode.
- **Web UI** ("sophia harness") — `web/index.html`, served by `sophia-harness`:
  chat, agent, live terminal, and a browser pane.

The runtime is **`sophia-harness`** (`rust/sophia-harness`): it serves
`/v1/agent` (the tool loop — browser, bash, files — plus **skills**), hosts the
web UI, and proxies OpenAI traffic (`/v1/chat/completions`, `/v1/models`) to an
upstream — the `qwen4-engine` on GPU, or any OpenAI-compatible server (e.g.
Ollama) in harness mode. Both frontends share this runtime, so a skill or tool
change applies to both. **`sophia-browserd`** (`rust/sophia-browserd`) is a
lazy, managed Chromium sidecar behind `sophia install` / `sophia use` /
`sophia browser`.

Entry points: `./run.sh` (serve; auto-provisions clients), `./run.sh install`
(provision the Rust clients), and the `sophia` command (dispatcher). See
[`AGENTS.md`](AGENTS.md) for the full component map and operating notes.

### Architecture at a glance

```
┌─────────────────────┐      ┌─────────────────────────────┐
│  CLI — sophia-rs    │      │  Web UI — sophia harness    │
│  (sophia / njn /    │      │  chat · agent · live        │
│  njn-sophia)        │      │  terminal · browser pane    │
│  /agent on          │      │                             │
└──────────┬──────────┘      └──────────────┬──────────────┘
           └───────────────┬────────────────┘
                           ▼
  ┌───────────────────────────────────────────────┐
  │                 sophia-harness                │
  │   one runtime for both frontends:             │
  │   /v1/agent (tools + skills) · web UI ·       │
  │   OpenAI proxy (/v1/chat/completions)         │
  │                                               │
  │   skills injected into every run:             │
  │    ~/.config/sophia-code/skills               │
  │    ~/.config/njn/skills            (user)     │
  │    <workspace>/.sophia/skills                 │
  │    <workspace>/.njn/skills         (project)  │
  └────────────────────────┬──────────────────────┘
                           ▼
  ┌───────────────────────────────────────────────┐
  │                      engines                  │
  │   GPU box:  qwen4-engine / seppia (RTX 4090)  │
  │   no GPU:   harness mode → HARNESS_UPSTREAM   │
  │             (Ollama or any OpenAI server)     │
  └───────────────────────────────────────────────┘

live mode (LIVE=true) — multi-tenant serving
┌────────────────────────────────────────────────────┐
│  login (bearer tokens · TOTP for admins)           │
│                                                    │
│  CLOUD drive — every user gets a private           │
│    production container (docker-<random>, own IP   │
│    from the sandbox pool, via sandboxd :8091)      │
│  LOCAL drive — owner/admin only, behind            │
│    LOCAL_KEY + 2FA                                 │
│                                                    │
│  state: YugabyteDB — per-user RLS, fail-closed     │
└────────────────────────────────────────────────────┘
```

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

### Kernel findings & recommendations (2026-12-18)
- **Fused MMVQ v1 (`NJN_FUSED_DENSE`), measured negative.** A fused kernel that
  quantizes the fp32/bf16 activation row into shared memory and runs the identical
  mmvq body is bit-exact vs the separated quantize+mmvq path (same greedy text,
  token for token) but 20-25% slower on decode: position-matched 2-pass A/B, 3
  reps, tg 145.5/159.5 base vs 117.8/115.8 fused (pp unchanged, as designed).
  Cause: every CTA re-quantizes the same activation row, and the fused variant
  bypasses the tuned small_k/halve_iters launch selection. Kept inert behind the
  env gate; default off.
- **The head GEMV has no efficiency headroom left**: 415 MB in ~442 us = ~98% of
  peak bandwidth. The per-token waste sits elsewhere: ~454 `quantize_q8_1`
  launches (477 us/tok), ~77 tiny Q6_K hyper-connection GEMVs (343 us/tok), and
  `gemm-fp` stragglers (347 us/tok).
- **Open data anomaly**: a raw dump of the head Q6_K tensor shows fp16-NaN bit
  patterns in ~0.7% of block `d` fields, which contradicts the model producing
  coherent output. Coarse-fine head work is parked until this is explained; do
  not build on that dump.
- **Recommendations, in order**: (1) producer-side q8_1 side-outputs — extend the
  convert-scratch pattern (`rms_norm` already emits bit-identical q8_1 rows) to
  the matmul producers, removing quantize launches with zero redundant work;
  (2) fold the per-layer HC Q6_K projections into the `dsv4_hc` kernels;
  (3) revisit the `dense_gemm` repack integration only after (1); coarse-fine
  head stays parked.

### Roadmap: closing the 2x gap (2026-12-19)

Same-suite gap to the reference engine: 229 vs 466 tok/s (agent suite, window 7;
~2.0x = engine floor ~1.4-1.7x × spec multiplier ~1.15-1.2x). Three findings
account for it; attainability assessed against measured data, ordered by
expected value:

1. **Quantize tax — partially attainable.** 453 `quantize_q8_1` launches/tok
   (0.47 ms) + 77 HC GEMVs (0.34 ms) + gemm-fp stragglers (0.35 ms) = 26% of
   kernel time vs the reference engine's 8%. Producer-side q8_1 side-outputs
   (convert-scratch extended to the matmul producers) remove redundant quantize
   launches with zero extra work — mechanism verified on the real model (87% of
   quantize events served from producer-written scratch), end-to-end effect
   pending the reversal A/B. But the fusable slice is ~13% of kernel time
   (PORT_PLAN "fusion ceiling"); the rest is inherent to quantized-activation
   GEMV at M=1 — an int8-TC GEMV measured as a decode regression, do not port.
   Gate: position-matched A/B ≥ +5% decode before baking in.
2. **Op count / serialization — partially shipped, remainder invasive.** 2125
   kernels/tok @ 2.9 µs vs 667 @ 7.8 µs; wall 1.47x vs kernel-time 1.18x with
   both GPUs 100% busy (work shape, not launch stalls). Concurrency
   (`GGML_CUDA_GRAPH_OPT=1`, now the shipping default) delivered +9.7% decode /
   +43% prefill and cut the floor 1.47x → 1.39x. Micro elementwise fusion
   measured negative at decode sizes (0.92-1.02x — latency-bound), so only
   fusion that removes a WHOLE kernel pays; next item is the KV codec fused into
   fattn (invasive). The reference engine's whole-step mega-graph is an
   engine-floor rewrite, not a patch — M2/M3 class.
3. **Verify shape — designed, not built.** Tree verify with per-slot GDN/conv
   state (rejection = slot-select, not recompute) + pruned head (0.14 vs our
   0.44 ms/tok) exist only as design: `qwen4-engine/spec/` carries the tree
   spec + simulator (losslessness verified under ASan/UBSan); build-out follows
   the ROADMAP speculation gates A-G. The pruned head is a model-format change,
   parked until the head Q6_K fp16-NaN anomaly is explained.

Stacked near-term ceiling from the measured levers: ~260-300 tok/s (spec-parity
cap ~260-275 per RESEARCH_REVIEW, plus the fusion slice on the plain floor).
Closing the full gap to the 466 agent-suite / 557-1032 domain numbers requires
the engine floor — GOAL.md M2 (≥455) / M3 (domain parity) — a kernel program,
not a config change.

### Serving stack
- `run.sh` + `qwen4-engine/scripts/fullvram_serve.sh`: one-command serve
  (plain / mtp3 / df2 modes), VRAM gating, port lifecycle.
- Graph-concurrency knob (`GGML_CUDA_GRAPH_OPT=1`): measured +9.7% decode /
  +43% prefill.
- `tools/agentd.py` (OpenAI-compatible gateway + agent tool loop), `web/` UI,
  `rust/` TUI client.
- Ports: `sophia-harness` serves the web UI + OpenAI surface on `0.0.0.0:2020`
  (exposed) and a loopback-only mirror on `127.0.0.1:8003` (what the TUI and
  bookmarks expect). The active engine binds loopback-only behind it: seppia,
  or the alt engine's `agentd` gateway, on `127.0.0.1:8081`; the alt stack's
  llama-server and vision sidecar use `8082` / `8084`.

## Open core — owning a private layer

Sophia is open core: the runtime, web UI and tooling are public, while a
deployment's product-specific parts (branded billing, proprietary models, extra
generation tools, private domains) live in a **private layer that never enters
the public tree**. The layer is config you own: a gitignored directory plus
three neutral hook points (sourced env file, a build probe for private Rust
features, and an optional web overlay script). Because the private code is
out-of-tree, `git pull` updates the core without ever touching your layer —
forks and deployments stay on track with upstream while keeping their private
surface private.

Guide: [`docs/private-overlay.md`](docs/private-overlay.md) · copyable skeleton:
[`overlay.example/`](overlay.example/)

## Layout

```
qwen4-engine/
  bench.sh              one-command baseline reproduction
  scripts/              harness: matrix runner, window scripts, VRAM gates
  prompts/              fixed chat + code prompt sets (8k / 32k / 128k)
  tests/                scheduler-level fork tests (see tests/README.md)
  kernels/moe/          MoE layer-0 kernel work
  kernels/dense_gemm/   fused fp-activation int8 GEMV
tools/                  agent gateway (agentd.py)
web/                    web UI
rust/                   Rust clients (sophia-rs TUI, sophia-harness, sophia-browserd)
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

## Running the server

`./run.sh` is the serve entry point; it delegates to
`qwen4-engine/scripts/fullvram_serve.sh`, which handles the VRAM gate, the
keepalive freeze, and the port lifecycle.

```bash
./run.sh            # start (default)
./run.sh stats      # start with quant-stats instrumentation (onsite/scratch counters)
./run.sh stop       # stop whatever serves $PORT
./run.sh restart
```

An optional, faster serving config for GPU boxes is the **seppia** engine
behind the harness proxy (stop first, to free the port):

```bash
./run.sh stop && ./run.sh --seppia --proxy 2020
```

It is opt-in — plain `./run.sh` above stays the general entry point on every
machine. `--seppia` runs the vendored seppia engine (full context window, the
fastest path); without it `run.sh` falls back to the default qwen4-engine
path, a smaller test-sized context. `--proxy 2020` puts the Rust harness proxy
on `0.0.0.0:2020` forwarding to the engine on `$PORT` (default `8003`).

### Model selection — `--model` / `NJN_MODEL`

`./run.sh --model <name|path>` picks what gets served. The standing default
lives in `.env` as `NJN_MODEL=<name>`, so no flag is needed day to day;
unset means `qwen4` (the historical default, unchanged behaviour).

| Name | Model | Engine | Vision |
|---|---|---|---|
| `qwen4` | Qwen4-35B-A3B UD-IQ4_XS (`models/UD-IQ4_XS/`) | `fullvram_serve.sh` (tuned: MTP/DFlash2 spec-decode, KV-VMM) | yes (mmproj) |
| `dory` | NVIDIA Nemotron Labs **Dory 2.0 4B** BF16 (looped GDP+attention, 2 loops/request) | `alt_serve.sh` on the dory-capable llama.cpp build | no — paired sidecar below |
| `inkling2-mini` (alias `inkling2`) | Thinking Machines **Inkling 2 Mini** UD-Q4_K_XL | `alt_serve.sh` (same build) | no — paired sidecar below |
| `qwen3vl` (alias `vision`) | **Qwen3-VL-4B-Instruct** Q8_0 + mmproj | `alt_serve.sh` | yes (native) |
| *path* | any `.gguf` file, or a directory holding one | `alt_serve.sh` | as the file allows |

Registry models missing from `models/` **download from Hugging Face on first
use** (the download *is* part of `--model`): `dory` from
`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`, `inkling2-mini` from
`unsloth/Inkling-2-Mini-GGUF`, `qwen3vl` from `Qwen/Qwen3-VL-4B-Instruct-GGUF`.
They land in `models/<name>/` (gitignored), so later starts are offline.

```bash
./run.sh --model dory             # serve Dory 2.0 4B (+ vision sidecar)
NJN_MODEL=dory ./run.sh           # same, standing default via .env
./run.sh --model /path/to/x.gguf  # any gguf on the dory-capable build
```

**Vision pairing.** Dory 2.0 and Inkling-2-Mini are text-only. When a text-only
main is selected, `run.sh` starts **Qwen3-VL-4B** beside it on `:8084` (the
sidecar) and exports `SOPHIA_VISION_URL` to agentd. Image attachments then ride
the sidecar: agentd asks it to describe each image and injects the description
as text, so the main model still answers image questions through the sidecar's
understanding — the web UI's image chip stays enabled (`has_vision` is reported
true for the pair). VRAM budget on a 24 GB card: Dory ≈ 10 GB + sidecar ≈ 5 GB.

The dory-capable build lives in `qwen4-engine/llama.cpp-dory/` (the
`nemotron-academia` branch of `shan18/llama.cpp` pinned at `c7a2009` — mainline
llama.cpp has Dory 2.0 only as open PR #32766; that branch also carries
`qwen4exp` + `inkling2`/`inkling2_loop`, so one binary serves every registry
model except the tuned qwen4 path). Build it once with:

```bash
cd qwen4-engine/llama.cpp-dory
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build-cuda --target llama-server --parallel
```

### Autostart as a service (survives reboot)

`./run.sh autostart` installs sophia as a **systemd user service** that starts
automatically at boot and restarts on failure. It is machine-local (it writes
`~/.config/systemd/user/sophia.service` and enables linger for your user) — it
is not baked into the repo, so every machine opts in itself. The unit runs the
canonical start: a best-effort `run.sh stop`, then `run.sh --seppia --proxy
2020` — never a bare `./run.sh`. Pass your own flags to change it
(`./run.sh autostart --seppia --proxy 8080`).

```bash
./run.sh autostart            # install + enable + start now
./run.sh autostart status     # service state + recent log
./run.sh autostart off        # stop + disable + remove the service
```

While the service owns the engine it pauses this repo's `seppia` keepalive
watchdog (and hands it back on stop), so the two never fight over VRAM.
Stopping it is therefore either `./run.sh autostart off`, or — if you only want
to take the server down without uninstalling the service —
`systemctl --user stop sophia`. (On a machine without systemd the command prints
the manual Task Scheduler / launchd equivalent instead of failing silently.)

The same start also brings up the **sandbox stack** (production docker daemon +
the per-user sandbox allocator), and a small supervisor
(`tools/sandboxd_keepalive.sh`, started by `run.sh`) keeps both converged: if
either dies — or fails to come up at boot — it is retried within seconds, so
the agent's per-user containers survive reboots and crashes. The containers
themselves are created with `--restart unless-stopped`, so docker brings them
back with the daemon.

### The `sophia` / `njn` / `njn-sophia` commands

`run.sh` installs three names for the same dispatcher: **`sophia`**,
**`njn-sophia`**, and **`njn`**. They are interchangeable — `sophia install
<package>`, `sophia use <browser|headless>`, and `sophia browser …` are
identical to `njn install <package>`, etc. Run any of them with no arguments to
launch the TUI against the server on `$PORT`.

### Public exposure & tunnels (goldtnl)

For the HTTP edge and tunnels, work from **`~/repo/goldtnl`** (the GSL-licensed
Caddy/frp replacement — `gntl-server` + `gntl-tunnel`, github.com/oliverbob/
goldtnl), or the built-in equivalents here: `rust/sophia-frps` (`gntl-server`)
and `rust/sophia-tunnel` (`gntl-tunnel`) are working copies of the same system,
and `auto-https-proxy` is the optional TLS edge. See `rust/README.md`
("Tunnel stack") for the current cutover status.

### Any machine, with or without a GPU

`run.sh` also runs on machines without an NVIDIA GPU (or without the engine
tree checked out). In that case it serves **harness mode** instead: the
`sophia-harness` binary hosts the sophia web UI (`web/`) + `/v1/agent` + an
OpenAI-compatible proxy on `$PORT`, forwarding to `HARNESS_UPSTREAM`
(default `http://127.0.0.1:11434/v1`, e.g. Ollama — or point it at a remote
GPU machine). Model weights on a GPU-less box are detected and left unused
with a warning rather than crashing the engine.

The first run provisions the machine automatically: it builds the clients if
missing and bootstraps rustup when there is no Rust toolchain (opt out with
`--no-install` or `SOPHIA_AUTOINSTALL=0`). `./run.sh install` does the same
provisioning explicitly.

```bash
./run.sh            # first run: auto-installs the Rust toolchain + clients if needed
HARNESS_UPSTREAM=http://gpu-box:8003/v1 ./run.sh   # serve the web against a remote engine
```

Environment (all optional):

| var | default | meaning |
|---|---|---|
| `DRAFTER` | `dflash2` | drafter mode: `dflash2`/`auto` -> df2, `mtp` -> mtp3, `hybrid` -> MTP+DFlash2 chain, `none` -> plain |
| `CTX` | `32768` | context size; VRAM-bound on a 24 GB card (128k OOMs) |
| `PORT` | `8003` | public port (agentd gateway: web UI + OpenAI-compatible API) |
| `HOST` | `0.0.0.0` | bind address clients connect to |
| `DRAFTER_PATH` | repo `models/` copy | DFlash2 drafter gguf (sophia tree as fallback) |
| `THREADS` | `8` | CPU threads for the engine; `off`/`single` = 1 |
| `SLOTS` | `4` | concurrent connections sharing one VRAM-resident model (`--parallel`; weights load once, KV is per-slot; per-connection ctx = CTX/SLOTS — set `1` for full 32K single-session). VMM grow-on-demand KV auto-disables when SLOTS>1 (parallel-slot illegal-access crash, isolated 2026-12-19). `--seppia` mode maps it to seppia `--max-batch` (v0.8.0+ binaries; older stay single-stream). Launch-time: restart to change |

Pass-through knobs (env, forwarded to `fullvram_serve.sh` / the engine):
`KVFLAGS` (KV quant, e.g. `-ctk q8_0 -ctv q8_0`), `AIMD` / `CHAIN` / `CORPUS`
(df2-mode draft knobs), `COMBO` (mtp3 serving-knob pack), `SPEC_EXTRA`,
`GGML_CUDA_GRAPH_OPT` (graph concurrency; shipping default 1), and
`LLAMA_FFN_MOE=1` (opt-in fused MoE expert chain for prefill; see
`qwen4-engine/MOE_FUSED_INTEGRATION.md`).

Notes: starting takes the port (anything else on it, e.g. the reference
server, is stopped), freezes the seppia keepalive watchdog for the session,
and gates on free VRAM (~22 GB for full offload) before loading.

### Browser sidecar — `sophia install` / `sophia use`

`sophia-browserd` lives in `rust/` and is built + installed by `run.sh` like the
other clients. It is a lazy, package-managed Chromium for the agent and for
one-shot screenshots — nothing is downloaded until you ask:

```bash
sophia install headless     # small headless-only Chromium (chrome-headless-shell)
sophia install browser      # full headed Chromium (pulls headless as a dep)
sophia use headless         # default sidecar launches to headless
sophia use browser           # ... or headed (the default)
sophia browser status       # installs, resolved binary, current mode
sophia browser run <url> [--screenshot P] [--headless] [--w N] [--h N]
```

Resolution order is `$SOPHIA_BROWSERD_EXEC` → managed install → system
chromium/chrome, so a box that already has a browser downloads nothing. State
(resumable downloads, mode, progress) lives under
`~/.local/share/sophia-browserd/`. The `sophia` dispatcher routes `install`,
`use`, and `browser` to the sidecar and everything else to the TUI
(`sophia-rs`).

### Voice in/out — `./run.sh voice`

The voice call surface (plus the TUI mic key and audio-attachment
transcription) runs on a pluggable whisper backend — OpenAI whisper CLI,
whisper-ctranslate2, or whisper.cpp — chosen in `.env`
(`SOPHIA_STT_BACKEND`); replies are spoken by the Kokoro-82M TTS server
(`tools/voice/`). Both are CPU-first: on a machine where the GPU belongs to
the model engine, the voice stack never touches VRAM.

```bash
./run.sh voice          # install the STT backend named in .env (+ its model)
./run.sh voice tts      # provision the Kokoro TTS server (venv + ~354 MB model)
./run.sh voice status   # what is installed, what is running
```

A plain `./run.sh start` auto-installs the backend named in `.env` (once)
and starts TTS when `SOPHIA_VOICE=1`. Backend comparison, model table, env
reference and troubleshooting: **docs/voice.md**.

### Hybrid drafter: serving & benchmarking

The hybrid spec chain (`--spec-type draft-mtp,draft-dflash2` — MTP drafts
first, DFlash2 covers the rounds MTP skips) is served with:

```bash
DRAFTER=hybrid ./run.sh            # hybrid mode on port 8003
```

Benchmark harness (one server load per config, identical prompts, temp 0,
median over 5):

```bash
cd qwen4-engine
bash scripts/serve_autorecover.sh run bash scripts/hybrid_window.sh
```

- `scripts/hybrid_window.sh` — position-matched A/B window: probes the live
  production server on :8003 (`ref`) first, then the njn configs in the order
  mtp → hybrid → plain → hybrid → mtp (the reversed second pass controls for
  position; identical configs at different positions bound the noise). q8_0
  KV, graph-concurrency default; logs under `logs/hybrid_window.<stamp>.*`.
- `scripts/hybrid_smoke.sh` — correctness smoke: loads the hybrid chain,
  fires 4 sequential requests on one slot (the cross-request KV-staleness
  case), fails on truncated generations or position errors in the server log.
- `scripts/serve_autorecover.sh` — wrapper for running GPU windows while the
  production server is the active inference backend: holds the keepalive
  watchdog's bench lock for the duration, then guarantees the server is back —
  `run` exits 0 only after a 1-token completion succeeds. Also `wait [secs]`
  (blocks until healthy) and `status`.

## Live mode — sandboxed multi-user serving

`.env` (gitignored; template `.env.example`) switches the harness into
**live mode** with `LIVE=true`:

- **Login required.** Every user signs in (`POST /v1/auth/login`, or the UI
  login screen) before the harness or the sandbox allocator serves anything;
  sessions are bearer tokens (`X-Sophia-Token`), 12 h, refreshed on use.
- **Per-user production.** Each logged-in user gets a private container
  `docker-<random>` (default OS, own IP from the sandbox pool) — that is
  their **Cloud** drive after login. Containers are labelled with the
  account; start/stop/exec/logs/remove are tenant-checked, so nobody can
  reach anyone else's sandbox.
- **Local is owner-only.** The **Local** drive tab is hidden from everyone
  but admins (`ADMINS=` in `.env`), and is additionally locked server-side
  behind `LOCAL_KEY` (send it as `X-Sophia-Local-Key`). Empty `LOCAL_KEY`
  = locked for everyone.
- **Rotatable key + 2FA.** The admin **Settings** sheet enrolls a Google
  Authenticator (TOTP, RFC 6238) and rotates `LOCAL_KEY` with a code —
  ordinary users have no access to either. Rotation writes `.env` in place.

Accounts live in `.env` as `user:salt:sha1hex` entries. The recommended way
to create them is the **/live setup console** (`http://<host>:<port>/live`):
on a fresh system it offers one-shot owner setup (username + password; salt
and hash are generated automatically), then enforces password + TOTP login
(Google Authenticator) for **admin** accounts. Non-admin users sign in with
password only — but 2FA is there if they want it: **Account → 2FA** lets any
user enroll their own authenticator (QR scan), and their logins then require
a code. Admins can clear a user's 2FA from the console (*users* list →
`2fa`). From the console you also: manage
users, rotate the 256-bit `LOCAL_KEY`, **set/rotate the database role
passwords** (`sophia_app` / `sophia_owner` — verified against the live
database before `.env` is touched), and **enable/disable live mode itself**
(disabled = plain single-user default; enabled = login-gated sandboxed
serving). Flipping live mode is gated: admin account + enrolled 2FA + a
**login test** (fresh password+TOTP verification, 15-minute TTL) must all
pass first, so you can never lock yourself out mid-flip. Once any account
exists the console is admin-only. CLI equivalent: `python3 tools/acc.py add
<user>`.

**Registration** — invite codes are **optional by default**: `/register` (and
the Register tab of the login veil) creates an account without any code.
Admins can flip *open registration* off in the console (*Registration invites*
card) to require admin-minted codes — single- or multi-use, `drive/invites.json`
(gitignored), consumed atomically so two people can't redeem the same code.
Mint codes from the console and send `/register?code=…` links for tracked
invites. New accounts are ordinary users: their own production container and
cloud drive, no admin rights.

`./run.sh` sources `.env` and, in harness mode with `LIVE=true`, keeps
`tools/sandboxd.py` (the sandbox allocator, port 8091) running; it validates
tokens against the harness. `LIVE` unset/false = plain single-user mode.

**External access** — when the harness binds anything other than loopback
(`--host 0.0.0.0`, a LAN IP, or the tunnel), live mode is **forced** even if
`.env` says `LIVE=false`: functional routes then require either

- a **registered session** (the login flow above), or
- the **access key** `SOPHIA_ACCESS_KEY` in `.env`, sent as the
  `X-Sophia-Access-Key` header or `?access_key=` query param — the rotatable
  machine API for callers outside the logged-in flow. Drive/sandbox APIs and
  everything under `/v1/admin/*` still require a real session.

Additionally, non-loopback requests must originate from a page under one of
the configured **public domains** (`SOPHIA_PUBLIC_DOMAINS`, comma-separated —
`Origin`/`Referer` checks accept that domain and its subdomains) or present
the access key; with the variable unset, no public domain is trusted and
external callers need the key. Loopback (`127.0.0.1`/`::1`) is untouched. The
public surface stays open: `/health`, `/`, `/live`, `/register`, `/assets/*`
and the `/p/` capability URLs. **Rotating the key**: set a new
`SOPHIA_ACCESS_KEY` in `.env` — it is re-read on every request, takes effect
immediately, and touches nothing else.

**User-drives database.** The durable state behind the cloud drives (users,
drives, file index, audit, sandbox registry) lives in a self-hosted
**YugabyteDB** (Apache 2.0, distributed SQL) inside the production docker
environment — never on a dev machine. Schema, deployment, and ops:
[`drive/db/`](drive/db/README.md). Point `DATABASE_URL` in `.env` at it;
empty = feature disabled. Per-user isolation is enforced twice: container
labels/ownership in sandboxd, and fail-closed RLS policies in the database.

## API keys — metered access for users

`METERING=true` in `.env` turns on the API-key mechanism: hand a user a
key and they can call the OpenAI-compatible surface from anywhere — no
account, no login:

```
# mint (admin session, or on the server):
python3 tools/apikey.py add alice --token-limit 5000000    # or POST /v1/keys
# use:
curl http://<server>:8003/v1/chat/completions \
  -H "Authorization: Bearer sk-sophia-…" -H 'content-type: application/json' \
  -d '{"model":"…","messages":[{"role":"user","content":"hi"}]}'
```

- Keys are `sk-sophia-…`, accepted as `Authorization: Bearer`,
  `X-Sophia-Api-Key`, or `?api_key=`. Only the SHA-256 is stored; the
  plaintext is shown once at creation.
- **Metering** (like Claude/Codex/Ollama): per-key request count and
  prompt/completion/total tokens, plus a per-completion usage log. Read it
  with `GET /v1/usage` (the key itself) or `tools/apikey.py usage <id>`.
  An optional lifetime cap (`--token-limit`) answers 429 once spent.
- **Model-only**: keys reach `/v1/chat/completions`, `/v1/models`,
  `/v1/usage` — drives, the agent, the browser pane and the terminal stay
  with logged-in users.
- Keys live in their own database: `~/.config/sophia/api-keys.db` (SQLite,
  0600, `SOPHIA_API_KEYS_DB` overrides) — machine-canonical, so every
  harness surface on the box (any port, any cwd) shares one store. The
  harness creates it on first use (migrating an older repo-local
  `drive/api-keys.db` once); `run.sh install` provisions it. It is never
  tracked by git.
- Management: `python3 tools/apikey.py {init,add,list,revoke,usage}` or
  `GET/POST /v1/keys` + `POST /v1/keys/revoke` (admin).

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

## Live camera on voice calls

While a call is open, the camera sheet streams a live view to Sophia: one
downscaled JPEG per second (≤512 px long edge, JPEG q≈0.6) rides the call
socket as a `video_frame` message. The harness keeps only the newest frame in
the call's ephemeral slot and attaches it to each voice turn, so Sophia
answers against what your camera sees *now*, not a snapshot of when the sheet
opened. The cadence is the `setInterval` period in `camLiveStart()` in
`web/index.html` (1000 ms today); the status pill in the sheet reports call
state (`Listening… / Thinking… / Speaking…`) and whether the feed is live.

Framing lives in the voice system prompt (`rust/sophia-harness/src/voice.rs`):
the frame is never called a photo — it is Sophia's own live camera, seen from
her point of view. The conversation stays the topic and the view is context:
she speaks from inside what she sees, in first person, and mentions the view
only when it matters. The sheet carries a flip button (`#cam-flip`) that swaps
facing mode environment ↔ user mid-call by stopping the video track and
re-acquiring on the other mode; the call and the feed are uninterrupted.


## Talking head on voice calls (MuseTalk)

Voice calls can show a photoreal face that lip-syncs Sophia's replies. It is a
local sidecar, `tools/voice/face-server.py` (port 8300), running MuseTalk v1.5
in fp16 — no cloud, no per-member flag: the harness probes the sidecar's
`/still` when a call opens, and if nothing answers the call proceeds faceless
exactly as before.

The path a reply takes: the voice TTS pump posts each synthesised WAV to
`/speak`; the sidecar runs whisper-tiny over it and denoises the face crop at
25 fps (batch 4 on the 4090, faster than realtime), streaming JPEG frames as
`[pts_ms u32][seq u32] + jpeg` over its `/ws` socket. Those frames reach the
browser on a dedicated connection: the harness exposes `/v1/face`, which
proxies the sidecar's socket to whoever is logged in, so the call socket
stays audio-only and a dropped frame can never desync the voice path. The
sidecar pushes the idle still the moment a frame socket connects, and the
voice sheet draws every frame on a round canvas. Barge-in posts `/stop`,
which aborts the render mid-utterance.

The face itself is an avatar built once from a single portrait: landmarks,
VAE latents and the blend mask live in `~/repo/LiveTalking/data/avatars/<id>`
(rebuild with `/tmp/opencode/build-avatar.py`-style steps: landmarks →
face-parse mask → VAE latents). Weights live in `~/repo/MuseTalk/models` and
are symlinked into `~/repo/LiveTalking/models`.

VRAM is the constraint that shapes everything. The head holds ~2.6 GiB at
fp16 steady state, but `unet.pth` was saved on a GPU, so a naive load puts its
3.2 GiB of fp32 weights straight into VRAM and peaks ~5 GiB during the fp16
transition — fatal next to the engine. `face-server.py` therefore builds the
unet on CPU (`use_float16=True`, `device=cpu`) and moves it once. The engine
runs with `SEPPIA_VRAM=16gb` (16 GiB budget + ~1.3 GiB context/scratch): at
18gb the head and the engine do not fit on a 24 GiB card together, at 16gb
they do with ~2 GiB to spare for whisper and KV growth.

The sidecar runs as a user service — `sophia-face.service` (enabled, auto-restart,
survives reboots via linger): `systemctl --user status sophia-face`. Restart it
after rebuilding the avatar; the harness picks frames up on the next call.

The front camera previews mirrored (selfie convention, `.cam-pop video.mirror`
in `web/index.html`); the frames sent to Sophia stay true-orientation so
anything she reads comes through the way the world looks.

## GPU memory partition (one card, several hungry tenants)

The 4090 hosts the inference engine, the talking head, and small desktop
spikes. Each tenant gets a hard ceiling so nobody can starve another:

| tenant | ceiling | enforced by |
|---|---|---|
| seppia engine | ~15 gb resident: 12 gb pool budget + ~2.9 gb dense/drafter/context; KV capped at the 256k ctx | `--vram-budget` in `seppia_keepalive.sh` (env `SEPPA_VRAM_BUDGET`; pool budget, process total runs ~2.9 gb above it) |
| talking head (MuseTalk fp16) | ~4.4 gb | `torch.cuda.set_per_process_memory_fraction(0.18)`; on OOM it shrinks its own batch and retries — never the engine's memory |
| whisper STT | 0 gb GPU — runs CPU (`-ng`) | launch flag in `run.sh` |
| Kokoro TTS | 0 gb GPU — CPU onnxruntime | launch |
| reserve | remainder (~2-3 gb) for spikes/fragmentation | `sophia-vram-watch` warns under 700 MiB free |

Measured reality: engine ~17.5 gb resident at the 15 gb budget, head ~3-4 gb
when rendering, free ~2-3 gb. The watchdog (`sophia-vram-watch.service`) logs
free memory every 20 s and warns when the reserve is gone.
