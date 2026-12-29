# Sophia Code (sophiacode)

*sophia code* — the vibe-coding stack for the sophia engine. Command name: `sophia`.

## What it is

Sophia code is the terminal face of sophia: a native C++ client that talks to a sophia
server over its OpenAI-compatible API and lets you **describe what you want in plain
language while the agent plans, runs tools, and iterates on the machine**. It is the
CLI counterpart of the web UI: same server, same agent loop, same tools — different seat.

Three pieces, one stack:

| Piece | Role |
|---|---|
| `sophia` (client) | REPL + headless mode in your terminal; streams deltas, shows tool calls, keeps sessions |
| sophia server | the agent loop (`/v1/agent`), chat completions, stats, compaction |
| harness mode | the server with no weights: a proxy to any OpenAI-compatible upstream (ollama, a remote engine) so the CLI still works on a bare box |

## Why "vibe coding"

Vibe coding means you steer by intent, not by keystrokes: you say "make the tests pass"
or "profile this and tell me what's slow", and the agent reads the tree, edits files,
runs builds, observes failures, and retries until the outcome matches the vibe. The
terminal client keeps you in the loop — every tool call and result is printed as it
happens, Ctrl-C aborts a turn without losing context, and history stays scrollable.

## Using it

Build (from the repo root):

```sh
cmake --preset sm89 && cmake --build --preset sm89 --target sophia_code
./build/sm89/sophia            # REPL against http://127.0.0.1:8003
```

Headless / scripted:

```sh
sophia -p "summarize the failing tests in build/"      # prints the answer, exits
sophia --url http://box:8003 --model qwen4-dflash -p "…"
```

Inside the REPL:

```
sophia> /agent on
sophia> read src/cli/serve.cpp and tell me where the port is configured
  • read_file {"path":"src/cli/serve.cpp"}
  ✓ src/cli/serve.cpp:41  const int port = …
…
sophia> /status
  model: qwen4-dflash
  ctx: 541729 / 1048576
  queue: 0 run / 0 wait
```

Slash commands: `/help`, `/exit`, `/quit`, `/clear`, `/model <name>`, `/models`,
`/status`, `/agent [on|off]`, `/add <path>`, `/skills`, `/compact`, `/save [path]`.

Configuration lives in `~/.config/sophia-code/config.json`:

```json
{ "url": "http://127.0.0.1:8003", "model": "" }
```

`SOPHIA_URL` and the `--url` / `--model` flags override it. With no weights on the
server, start it with `./run.sh` (harness mode) and point sophia code at any
OpenAI-compatible upstream — the brain becomes whatever model that upstream serves.

## The recursive self-improvement goal

The long-term loop sophia code exists to serve:

1. **Act** — the agent edits code, builds, benchmarks, and runs on the consumer GPU.
2. **Measure** — telemetry (`[seppia:perf]`, `/v1/stats`, profiles) records what happened.
3. **Learn** — results feed back: suffix-drafting corpora from agent history, skills,
   compacted session memory.
4. **Repeat** — the next act starts smarter than the last.

On a single RTX 4090 today; the architecture (1M ctx, host-pinned tables, harness
abstraction) is the path to bigger consumer rigs later. First supported GPU: **4090**.

## Roadmap

- **Phase 1 (done):** REPL, headless `-p`, agent mode, slash commands, sessions save.
- **Phase 2 (done):** `@file` mentions (files inline, dirs list), `/add <path>` persistent
  context (recursive, capped), `--resume [FILE]` (latest session when FILE omitted).
- **Phase 3 (done):** skills — `SKILL.md` loading server-side and in the harness agent;
  `/skills` lists them in the client.
- **Phase 4 (done):** `/compact` (model-summarized recap), markdown rendering in the
  terminal (fences, headings, inline code/bold/italic; color only on a TTY), shell
  completions (`sophia --print-completions [bash|zsh]`), man page (`docs/sophia.1`).
- **Phase 5 (done):** full-screen TUI (opencode-style): welcome screen with block logo,
  live streaming conversation, right-hand context sidebar (tokens + % of context window),
  red-bordered input panel, model line, footer with cwd/branch/usage; Ctrl+P command
  palette, Shift+Tab agent toggle, Ctrl+C cancel/quit, resize-aware. Piped stdin or
  `SOPHIA_NO_TUI=1` falls back to the line REPL.

## Skills

A skill is a directory containing `SKILL.md`:

```md
---
name: demo-skill
description: one line the agent sees in its prompt
---
Free-form instructions the agent reads on demand.
```

Search order (all are scanned, first name wins): `~/.config/sophia-code/skills`,
`~/.config/seppia/skills`, `<workspace>/.sophia/skills`, `<workspace>/.seppia/skills`.
The name + description are listed in the agent's system prompt; the agent reads the
`SKILL.md` body itself when the task calls for it (skill roots are readable by the
file tools even outside the workspace). `sophia /skills` lists what is loaded.

## Naming

The binary and command are `sophia`. In prose this project is referred to as
**sophia code** or **sophiacode**; the engine itself keeps its own name (`seppia`
binary target, `sophia` install symlink for the server).