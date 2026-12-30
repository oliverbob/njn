# rust/ — the Rust track

The repo supports **two ways to open it** while the CLI migration proceeds:

| Track | What | How |
|---|---|
| **Legacy** | retired 2026-12-19 — C++ `sophon/` UI and `sophia_harness` removed; `tools/harness.cpp` ported to `rust/sophia-harness` | — |
| **Rust (only)** | `sophia-rs` client + `sophia-harness` proxy | `./run.sh -p "..."` or `cargo run -p sophia-cli -- -p "..."` |

Both read the same `~/.config/sophia-code/config.json` and honor `SOPHIA_URL`, so
they are drop-in interchangeable against the same server.

## Scope decision (what migrates, what doesn't)

**Migrated: the CLI.** `tools/sophia_code.cpp`, `tools/sophon/`, and
`tools/harness.cpp` are terminal/I/O work — SSE streaming, markdown, highlighting,
line editing, raw-mode TUI. Rust's ecosystem (tokio/reqwest, ratatui/crossterm,
pulldown-cmark, syntect, serde) replaces hand-rolled code, and the ownership model
removes the manual mutex/atomic juggling (title thread, session epochs, cancel).
The C++ sources are removed from the tree; rust/ is the only implementation.

**Not migrating: the engine (`src/core/`, `src/engine/`, `src/serve/`).** That code
is inseparable from the CUDA kernels (`nn::` wraps kernel launches; `live.cpp`
drives them). Porting it means FFI boundaries everywhere for safety gains the
advisors themselves called "incremental, not transformative" — and it would
destabilize the RSI measurement baseline (`docs/RSI_PROPOSAL.md`) we just
established. The engine stays C++/CUDA under the existing six-layer DAG and
perf-lint regime.

## Phases

1. **Headless client** (done): config load, SSE transport via reqwest
   (replaces the legacy curl-subprocess spawn), `sophia-rs -p "<prompt>"` streams
   a completion. Reasoning deltas go to stderr so stdout stays pipe-clean.
2. **REPL + agent mode** (done): REPL loop, `/v1/agent` streaming (tool events),
   in-session history, slash commands (`/help /exit /clear /model /models
   /status /agent`), Ctrl-C cancels an in-flight stream.
3. **TUI** (core done): ratatui/crossterm replacement for `sophon/` — transcript,
   composer, streaming render, tool activity cards with click-to-expand,
   wheel/PgUp/PgDn scroll with sticky-bottom follow, Ctrl-C cancel. Tabs,
   markdown, and syntax highlighting deferred (3.5/4).
4. **Polish libs**: pulldown-cmark + syntect replace hand-rolled markdown/highlight.
5b. **Live terminal** (done): WebSocket PTY server on `SOPHIA_WS_PORT` (default
    HTTP port + 1) — header `>_` button opens an xterm panel bound to the
    current agent workspace; mid-session `ssh <target>` respawns the pty.
    Agents reach the same ground via the `bash` and `ssh_exec` tools.
5. **Harness port** (done): `sophia-harness` crate — OpenAI-compatible proxy,
   agent loop, skills loader, stats endpoints, and a `browser` tool (headless
   Chromium over CDP: open/snapshot/click/type/eval/screenshot/tabs/close;
   `SOPHIA_BROWSER_CDP_URL` attaches to a live browser instead, gated by the
   `SOPHIA_BROWSER_ALLOW` origin allowlist). The web UI shows a live split-pane
   viewport while the agent drives it (`/v1/browser/stream` screencast SSE plus
   `/v1/browser/shot` one-shot JPEG refreshes). `tools/harness.cpp` removed.
6. **Cutover** (done 2026-12-19): C++ client retired; `run.sh` installs and
   falls back to the Rust binaries only.

## Parity checklist (phase 1)

- [x] config: `~/.config/sophia-code/config.json` (url/model/verbosity/compact_in/
      compact_out/recent_models), `SOPHIA_URL` env override
- [x] SSE streaming of `/v1/chat/completions` (event/data framing, `[DONE]`)
- [x] `reasoning_effort` passthrough (server field name per `src/serve/openai.cpp`)
- [x] REPL + slash commands (`/help /exit /clear /model /models /status /agent`)
- [x] `/v1/agent` streaming: turn/delta/tool_call/tool_result/error/done rendering
- [x] Ctrl-C cancels the in-flight stream (partial reply kept in history)
- [x] TUI: transcript + composer + status bar (ratatui, pty-verified)
- [x] TUI: tool activity cards, click-to-expand (mouse)
- [x] TUI: wheel/PgUp/PgDn scroll, sticky-bottom follow, Ctrl-C cancel
- [ ] TUI: tabs, markdown, syntax highlighting (phases 3.5/4)
- [ ] one-shot non-streaming mode (`chat_oneshot` exists in the client, unused)

## Build

Requires a Rust toolchain (rustup, minimal profile). First build fetches crates.

```bash
cd rust
cargo build            # debug
./run.sh -p "hi"       # release build + run against the local server
```

The repo-level `./run.sh` (server launcher) also provisions this client: it builds
`rust/` in release mode and installs `sophia-rs` into `~/.local/bin` on every run,
alongside the C++ `sophia` TUI (which stays the interactive default until the Rust
REPL lands — phase 2).

## sophia-browserd (browser sidecar)

A lazy, package-managed Chromium, vendored here as a workspace member and
built + installed by `run.sh` alongside the other clients. It downloads a
browser only when you ask, and surfaces it three ways: the `sophia install` /
`sophia use` / `sophia browser` commands (via the `tools/sophia` dispatcher), a
stdio JSON tool server (`sophia browser serve`), and one-shot shots.

```bash
sophia install headless      # chrome-headless-shell only
sophia install browser       # full headed Chromium (pulls headless as a dep)
sophia use headless          # default sidecar launches headless (or: browser)
sophia browser status        # installs, resolved binary, current mode
sophia browser run <url> [--screenshot P] [--headless] [--w N] [--h N]
```

Resolution order is `$SOPHIA_BROWSERD_EXEC` → managed install → system
chromium/chrome, so a box that already has a browser downloads nothing. State
(resumable downloads, mode, progress) lives in `~/.local/share/sophia-browserd/`.
The harness's own `browser` agent tool (phase 5 above) drives the system
Chromium directly and is independent of this sidecar.

## auto-https-proxy crate

Ported verbatim from `~/repo/sophia/auto-https-proxy` (2026-12-19) as a workspace
member: the HTTPS edge proxy. `cargo run -p auto-https-proxy -- <config.toml>`.

- TOML config: ACME account (staging by default, `production = true` for
  Let's Encrypt live), HTTP/HTTPS ports, compression knobs, and `[[routes]]`
  mapping a Host header to an upstream.
- Issues and renews a certificate per route domain (TLS-ALPN-01); the HTTP
  listener 301-redirects to HTTPS; the HTTPS listener reverse-proxies to the
  route's upstream with brotli/gzip/zstd compression and WebSocket tunneling.
- `src/bin/tunnel_agent.rs` ships with it (upstream tunnel agent).
- Tests: `cargo test -p auto-https-proxy`.

Not wired into `run.sh`: it is an optional public-exposure edge. The sophia
server's actual public exposure is the **tunnel system** — a public hostname
(for example `sophia.<your-tunnel-domain>`) → the harness's listen port
(currently `127.0.0.1:2020`; `run.sh` defaults to `8003`, so keep the entry
and `run.sh` in sync).

## Tunnel stack (replacing frp)

The frp pair (a public frps edge + gntl-managed frpc) is being replaced by
our own Rust implementation, **goldtnl** — "like http (caddy) and tunnel (frp)
in one":

- **`gntl-server`** (`rust/sophia-frps` here; canonical home
  `~/repo/goldtnl`, github.com/oliverbob/goldtnl): TLS + yamux + control channel
  + vhost routing.
- **`gntl-tunnel`** (`rust/sophia-tunnel` here, same source in goldtnl as
  `client/`): login, proxy registration, work connections, admin dashboard
  (`http://127.0.0.1:4041`).

Wire format, handshake and crypto are documented in
`rust/sophia-frps/PROTOCOL.md` (mirrored in goldtnl as `server/PROTOCOL.md`).
Both binaries are built here (`cargo build -p sophia-frps -p sophia-tunnel`)
and in goldtnl (`cargo build --release`); the goldtnl pair is the long-term
home, this tree keeps the working copies until cutover.

Status (2026-12-20): end-to-end verified on isolated ports locally and on
162.35.101.26 (server on 7001/7002, loopback-only, fresh token; production
frps/Caddy untouched). Cutover of public traffic (Caddy vhost forwarding +
retiring frpc/frps for sophia) is pending an explicit go-ahead — do not flip
it without one.