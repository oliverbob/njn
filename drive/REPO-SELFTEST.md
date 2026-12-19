# Goal: self-test the repo inside the incus box

## The goal, verbatim

> The reason I wanted you to install the image base and its clone is because we want to test
> this repo there. The goal is that the git clone (running in the box) will install seppia
> (renamed sophia), then start ./run.sh with or without a model. When run without a model, it
> will act as a harness, and will still show the details of the generation via the api.

## Environment

- **Box**: incus instance `ubuntu-base`, launched from the baked image `ubuntu-server-base`
  (see `INCUS.md`). Stack already inside: php 8.5 + fpm, mysql 8.4, caddy, git, curl.
- **Repo**: this repo (`seppia`). The working fork remote is `github.com:oliverbob/sophia.git`.
- **Flow under test**: clone in the box → install the engine ("seppia", renamed **sophia**) →
  `./run.sh` with or without a model.

## Flow

1. **Clone** inside the box. Auth is an open question (SSH deploy key vs https token); the
   host remote is SSH (`git@github.com:`), which needs a key in the box.
2. **Install**: `./install.sh` fetches the prebuilt fatbin
   (`seppia-linux-x86_64-cu134|cu128.tar.gz`) into `~/.local/bin`. "Renamed sophia" means the
   installed/invoked binary should be `sophia` — decide between a rename/symlink at install time
   or a project-level rename (open question). Source-build fallback (`cmake --preset` + CUDA)
   exists but is heavy inside a container.
3. **Run matrix**:
   - **with model**: `./run.sh` → `serve` with `Qwen4-35B-A3B-UD-IQ4_XS` GGUF shards + DFlash2
     drafter. Prereqs: GPU visible in the box and weights on disk (open questions).
   - **without model (harness)**: `./run.sh` in harness mode must still start the server and
     serve the APIs (OpenAI `/v1/chat/completions`, `/v1/responses`; Anthropic `/v1/messages`;
     built-in chat UI), and still **show the details of the generation via the api** — i.e.
     per-generation telemetry/stats are exposed even with no real model behind the wheel.

## Acceptance checklist

- [ ] `git clone` works inside the box (auth resolved)
- [ ] install produces a working `sophia` binary inside the box
- [ ] `./run.sh` **with** model completes a chat completion end-to-end (if GPU+weights land)
- [ ] `./run.sh` **without** model: server up; API answers; generation details visible via the
      API in harness mode
- [ ] any deviation (renames, flags, missing prereqs) recorded in this file

## Decisions (locked 2026-12-14)

1. **GPU passthrough: ON.** The incus box gets the physical GPU attached
   (`incus config device add ubuntu-base gpu gpu`), so the with-model row of the matrix is
   testable in-box, not just on the host.
2. **Binary rename: binary rename at install.** The installed artifact is invoked as
   `sophia` (rename/symlink produced by the install step), not a project-wide rename.
3. **Harness mode semantics:** run without a local model, the harness still serves the full
   API surface, and the **model is chosen per-request via the API** (request `model` field),
   not at startup. Generation details/telemetry remain visible through the API in this mode.

## Open questions

1. **GPU in the box?** The incus container currently has no GPU device; the host owns the RTX
   4090. Without passthrough, matrix row (a) is host-only and the box exercises harness mode.
2. **Weights**: the two GGUF shards + DFlash2 drafter — download inside the box, or bind-mount
   from the host path?
3. **"renamed sophia"**: binary rename at install, project rename (`project(seppia)` →
   `project(sophia)`), or both?
4. **Clone auth inside the box**: deploy key vs https token.
5. **"details of the generation via the api"** precisely: `/v1/*` telemetry fields, the web HUD,
   or both?

## Related

- `INCUS.md` — the box, image, networks, DNS posture
- `PROVISIONING.md` — how the box was built and baked
- `UFW-EGRESS.md` — why container egress was dead and the fix
## Status (2026-12-14)

- **GPU passthrough: ON.** `incus config device add ubuntu-base gpu gpu`; driver libs +
  `nvidia-smi` copied into the guest; `nvidia-smi` works inside the box (RTX 4090, 24564 MiB).
- **Weights in box**: bind-mounted at `/opt/models` (DFlash2 + UD-IQ4_XS), no re-download.
- **Clone in box**: `/root/sophia` via anonymous https (repo is publicly clonable).
- **Install in box**: `install.sh` ran; `sophia` symlink → `/root/.local/bin/seppia`.
- **Harness**: `tools/harness.cpp` → cmake target `sophia_harness`. Verified end-to-end
  against a stub OpenAI-compatible upstream: SSE passthrough, per-line streaming,
  `first_byte_ms` / `total_ms`, upstream `usage` capture, final `harness` event.
  `run.sh` now falls back to harness mode when weights are missing
  (`HARNESS_UPSTREAM`, default `http://127.0.0.1:11434/v1` = ollama).
- **Blocked**: real-model streaming via ollama — the host's own seppia server (PID 6351,
  22.7 GiB VRAM) owns the 4090, leaving ~900 MiB free; ollama OOMs on every model.
  Needs the host seppia paused, a smaller model, or a second GPU.
- **Open**: in-box build of `sophia_harness` (box lacks cmake/g++; install
  build-essential+cmake in the box, or ship a compatible prebuilt binary).
- **Real-model streaming: VERIFIED** (2026-12-14). Harness proxied a CPU-only ollama
  (`CUDA_VISIBLE_DEVICES=` + `VK_DRIVER_FILES=/nonexistent-icd`, port 11435, model
  `nemotron-3.5-bolt:latest`): 58 SSE events passed through verbatim (role/content/reasoning
  deltas) plus the harness tail event (`first_byte_ms`, `total_ms`). The GPU path stays
  blocked only by the host's own seppia server holding the 4090; no harness change needed.

## Status (2026-12-14, second pass: two-box proof)

- **Box 1 (`ubuntu-base`) + Box 2 (`sophia-test2`, fresh from the baked image, no GPU passthrough):
  clone → `install.sh` → `./run.sh` harness mode all proven.** Box 2 exercised the no-GPU
  install path (nvidia-smi absent → cu128 default, doctor ok). Box 1 exercises the GPU path.
- **Harness mode verified on both:** streaming `POST /v1/chat/completions` passes upstream SSE
  verbatim and appends the tail event `{"harness": {first_byte_ms, total_ms, usage}}`.
- **Fixed + pushed:** `652dc5d` (CMake now installs `sophia_harness` into the release tarball;
  `run.sh` locates it on PATH, `~/.local/bin`, or the build dir), `26acf5c` + ps1 parity commit
  (`install.sh`/`install.ps1` parse the `CUDA UMD Version:` header driver 620+ prints; before
  this, box 1 silently got cu128 on a 13.5 driver). Box 1 now installs cu134: doctor reports
  toolkit 13.4, `l2_hints on`.
- **Deviation — fresh-image DNS:** a fresh instance ships `/etc/resolv.conf` as a dangling
  symlink to `/run/systemd/resolve/stub-resolv.conf` (systemd-resolved not running), so
  `git clone` fails with "Could not resolve host". Box 2 was fixed by replacing it with a real
  file (`nameserver 10.88.0.1`, `nameserver 1.1.1.1`). Provisioning must do this for every box.
- **Deviation — harness binary for released tarballs:** v0.6.4 predates the harness, so boxes
  get `sophia_harness` by copying the host-built binary until the next release tag cuts
  (CMake install rule guarantees inclusion afterwards).
- **Deviation — harness mode is API-only:** routes are `/`, `/v1/models`,
  `/v1/chat/completions`; no web UI and no Anthropic `/v1/messages` in harness mode.
- **Still blocked (unchanged):** with-model row in-box — the host's own seppia server holds
  ~23 GiB of the 4090; needs the host server paused, a smaller model, or a second GPU.
- Box 2 kept running at 10.88.0.123 for inspection; delete with `incus delete sophia-test2`.
- **Web UI in harness mode (2026-12-14):** `sophia_harness` now serves the built-in chat UI at
  `/` (looks for `web/index.html` under cwd, `SEPPIA_WEB_DIR`, or `index.html`; falls back to
  the JSON status line when absent), plus `/health` and a minimal `/v1/stats` so the UI's pollers
  stay quiet. Verified on `ubuntu-base` from the host: `http://10.88.0.78:8003/` renders the UI,
  chat streams through to the stub upstream with the harness tail event. Agent mode stays
  unavailable in harness mode (no local engine); the UI self-selects chat mode when stats
  report no agent.
