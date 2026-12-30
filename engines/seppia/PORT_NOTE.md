# engines/seppia — vendored seppia engine (sophia fork)

Provenance: copied 2026-12-18 from `~/repo/sophia` (sophia's tailored seppia
fork, HEAD `0b567b7` — "web: agent mode drives chat-transport servers"),
which is the build the :8003 reference server runs. NOT the upstream
`~/repo/seppia` tree: sophia's fork carries the UI/TUI/harness tailoring
(this repo's harness targets it).

Excluded from the copy: `build/`, `.git/`, model/data directories
(`Qwen4-35B-A3B/`, `Qwen2.5-0.5B-Instruct-GGUF/`, `engine/`, `drive/`,
`auto-https-proxy/`, `rust/`). Code + third_party only (~32 MB).

Licenses: see `LICENSE` (BSL 1.1 with Additional Use Grant) and
`LICENSE-SOPHIA`. njn use is personal/non-commercial research — inside the
grant; keep both files with the tree.

Build: `cmake --preset sm89 && cmake --build` (or `BUILD=1 ../seppia_run.sh`).
Run: `../seppia_run.sh` (port `SEPPIA_PORT`, default 8003) or
`../run.sh --seppia` from the njn root. Only the repo build
(`build/sm89/seppia`) is used; there is no upstream/sophia fallback.

Web UI: `GET /` serves `$SEPPIA_WEB_DIR/index.html`, then `./web/index.html`
relative to cwd (the njn root when launched via `../run.sh --seppia`), falling
back to the copy embedded at build time. `web/index.html` is a symlink to the
njn root's `web/index.html` (our UI), so the embedded copy is our UI too.