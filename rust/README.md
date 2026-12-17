# rust/ — the Rust track

The repo supports **two ways to open it** while the CLI migration proceeds:

| Track | What | How |
|---|---|
| **Legacy (default)** | C++ `sophon/` UI + `sophia`/`sophia_harness` binaries | CMake build as usual (`cmake --build build/sm89 --target sophia sophia_harness`) |
| **Rust (in progress)** | `sophia-rs` client in this folder | `./run.sh -p "..."` or `cargo run -p sophia-cli -- -p "..."` |

Both read the same `~/.config/sophia-code/config.json` and honor `SOPHIA_URL`, so
they are drop-in interchangeable against the same server.

## Scope decision (what migrates, what doesn't)

**Migrating: the CLI only.** `tools/sophia_code.cpp`, `tools/sophon/`, and
`tools/harness.cpp` are terminal/I/O work — SSE streaming, markdown, highlighting,
line editing, raw-mode TUI. Rust's ecosystem (tokio/reqwest, ratatui/crossterm,
pulldown-cmark, syntect, serde) replaces hand-rolled code, and the ownership model
removes the manual mutex/atomic juggling (title thread, session epochs, cancel).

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
5. **Harness port**: `sophia_harness` (OpenAI-compatible proxy) as its own crate.
6. **Cutover**: rename `sophia-rs` → `sophia`, retire the C++ client, keep the
   engine untouched.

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