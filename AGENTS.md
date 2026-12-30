# AGENTS.md — orienting yourself in `njn` / sophia

Read this before working in this repo. It says what **sophia** is and how the
pieces fit, so you don't re-derive the architecture every session.

## Hard rules

- **NEVER read, cat, grep, or dump `.env` (or any secrets/env file) in this
  repo.** Agents must not open it, even to "check a variable". Code reads it
  at runtime; if you need to know whether a variable exists, ask the user or
  check `.env.example` / the docs instead.

## What sophia is

Sophia is a local **agent + chat workspace** for serving Qwen4-35B-A3B (or any
OpenAI-compatible model). It has two frontends over one shared agent runtime:

- **TUI** — the `sophia` command → `sophia-rs` (crate `sophia-cli`). Terminal
  client; `/agent on` switches to tool-using agent mode.
- **Web UI** ("sophia harness") — `web/index.html`, served by `sophia-harness`:
  chat, agent, live terminal, and a browser pane.

The shared runtime is **`sophia-harness`**: it runs the agent loop
(`/v1/agent` — tools + **skills**), hosts the web UI and `/v1/browser/*`, and
proxies `/v1/chat/completions` + `/v1/models` to an upstream (the GPU engine, or
any OpenAI server such as Ollama in harness mode). **Anything you change in the
runtime affects both frontends** — that is why one skill serves the TUI and the
web UI alike.

## Component map (all under `rust/`, one Cargo workspace)

| crate | binary | role |
|---|---|---|
| `sophia-cli` | `sophia-rs` | TUI / CLI client ("sophia code") |
| `sophia-harness` | `sophia-harness` | agent runtime (`/v1/agent`, tools, skills) + web server + OpenAI proxy |
| `sophia-browserd` | `sophia-browserd` | lazy managed-Chromium sidecar (`sophia install/use/browser`) |
| `sophia-stt` | — | lib: speech-to-text backend resolution shared by both frontends (voice call, mic key, attachment transcription); see `docs/voice.md` |
| `sophia-frps` | `gntl-server` | goldtnl tunnel server (optional) |
| `sophia-tunnel` | `gntl-tunnel` | goldtnl tunnel client (optional) |
| `auto-https-proxy` | — | TLS edge proxy (optional) |

The model engine is `qwen4-engine/` (a llama.cpp fork), served on GPU via
`run.sh`. With no GPU / weights, `run.sh` falls back to **harness mode**
(`sophia-harness` proxies to `HARNESS_UPSTREAM`, default a local Ollama).

**Edge / tunnel work happens in `~/repo/goldtnl`** — the GSL-licensed Caddy+frp
replacement (`gntl-server` + `gntl-tunnel`, github.com/oliverbob/goldtnl) — or,
for self-contained setups, sophia's own built-in HTTP server / proxy / tunnel
inspired by it. The `sophia-frps` / `sophia-tunnel` crates here are working
copies of that same system; prefer `~/repo/goldtnl` as the canonical home.

## The `sophia` command (dispatcher)

`tools/sophia` (installed as `~/.local/bin/sophia`) routes:
- `sophia install <headless|browser>`, `sophia use <browser|headless>`,
  `sophia browser <status|run|serve|…>` → **sophia-browserd**
- everything else → **sophia-rs** (the TUI; auto-starts a server if the port is
  closed)

It is installed under three interchangeable names — **`sophia`**, **`njn`**, and
**`njn-sophia`** (all three resolve to the same `tools/sophia` dispatcher).
`njn install <package>` / `njn-sophia install <package>` are identical to
`sophia install <package>`; the package/download-management surface is the same
dispatcher under any of the three.

## Skills — how the agent is instructed

`sophia-harness` injects skills into the agent's system prompt every run. It
scans, in order:
1. `~/.config/sophia-code/skills`
2. `~/.config/njn/skills`
3. `<workspace>/.sophia/skills`
4. `<workspace>/.njn/skills`

Each skill is a directory with a `SKILL.md` (YAML frontmatter `name` +
`description`; the agent is told to read the file before applying it). Notes:
- The TUI sends `workspace = current_dir`, so **user-level**
  (`~/.config/njn/skills`) is the reliable home for always-on guidance; a
  project-level `.njn/skills` skill only loads when the agent's workspace is this
  repo.
- Sandboxed (non-admin) agent runs load **no** host skills, by design.
- Present: `sophia-browser` (drive the managed Chromium — read its `SKILL.md`
  before any web/browser task), `agent-capabilities` (repo-level: what each
  runtime can actually do — check it before answering capability questions,
  e.g. subagents), `skill-crafting` (how Sophia creates new skills/tools —
  the recursive self-improvement playbook), and `software-engineering`
  (user-level).
- Browser work is delegated: whenever a browser is opened or driven (sophia-
  browserd, the harness `browser` tool, or `sophia browser run`), hand the task
  to a subagent instead of running it inline in the main session. The
  `sophia-browser` skill carries the same rule.

## Browser sidecar quick reference

```
sophia install browser        # fetch managed Chromium (resumable)
sophia use headless|browser   # default launch mode
sophia browser status          # what's installed / which binary resolves
sophia browser run <url> --screenshot out.png [--headless] [--w N] [--h N]
```

Resolution: `$SOPHIA_BROWSERD_EXEC` → managed install → system chromium/chrome.
State: `~/.local/share/sophia-browserd/`. The harness `browser` *tool* finds a
binary via `$SOPHIA_BROWSER_BIN`/PATH — it does **not** auto-use the managed
download; see the `sophia-browser` skill.

## Operating notes

- Serve: `./run.sh` (start) · `stats` · `stop` · `restart`.
- Provision clients: `./run.sh install` (builds + installs `sophia-rs`,
  `sophia-harness`, `sophia-browserd` into `~/.local/bin`).
- Build everything: `cd rust && cargo build --release`.
- History / decisions: `WORKLOG.md`; agent session ledger: `AGENT_LOG.md`.
  Both are **local-only** (gitignored): they carry infra detail that must not
  ride in the public tree.