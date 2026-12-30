---
name: agent-capabilities
description: What the sophia agent runtimes can actually do — the tool surface of each runtime, subagent/task status, and the rule for answering capability questions. Use whenever anyone asks (or you wonder) whether sophia can do X — especially subagents.
---

# Sophia agent capabilities — what each runtime can actually do

Sophia has three agent runtimes. Which tools exist depends on which one is
serving `POST /v1/agent`. **Never claim a capability that is not in the
serving runtime's tool schema — check, don't recall** (see Rules).

## How to tell which runtime is serving

```
ss -tlnp | grep 8003        # which binary holds the port the CLI points at
```

- `seppia` → Runtime A (GPU mode, `run.sh --seppia` / autostart)
- `sophia-harness` → Runtime B (harness mode, what `tools/sophia` auto-starts)
- `python3 tools/agentd.py` → Runtime C (standalone gateway; not the default)

The `start` SSE event of a `/v1/agent` run also lists the offered tools.

## Runtime A — seppia engine (GPU mode)

Source of truth: `engines/seppia/src/serve/agent.cpp` (`agent_tool_schemas`).

| tool | notes |
|---|---|
| `read_file`, `write_file`, `edit_file` | workspace-constrained file tools |
| `list_dir`, `set_workspace` | navigation |
| `web_fetch`, `web_search` | research (curl-backed) |
| `bash` | build mode only; plan/read-only mode drops the write + bash tools |
| `task` | spawn a subagent: fresh context, own tool budget, reports back as the tool result |

Subagent caps: `AGENT_SUBAGENT_DEPTH` (default 2, `0` disables `task`) and
`AGENT_SUBAGENT_TURNS` (default 16), read at serve start. The child runs
synchronously inside the parent's stream; its progress rides the same SSE
connection as `sub_*` events, which the web UI and TUI render as a subagent
card. Design + protocol: `tools/SUBAGENTS.md`.

## Runtime B — sophia-harness (Rust, harness mode / fallback)

Source of truth: `rust/sophia-harness/src/agent.rs` (`tools_schema`).

`list_dir`, `read_file`, `write_file`, `bash`, `set_workspace`, `member_stats`,
`web_search`, `browser`, `ssh_exec`, `serve_viewer`. Sandboxed (non-admin) runs lose `browser`
and `ssh_exec`. **No `task` tool either.**

## Runtime C — agentd.py (Python gateway)

`python3 tools/agentd.py` (default :8003, `AGENTD_PORT`/`BACKEND_URL` env).
Same file tools as Runtime A **plus `task`** — a synchronous subagent
(`description` + `prompt`; fresh context; child streams as `sub_*` events).
Caps: `AGENT_SUBAGENT_DEPTH` (default 2), `AGENT_SUBAGENT_TURNS` (default 16).
Design + protocol: `tools/SUBAGENTS.md`. This gateway is **not wired into the
default serving path** — running seppia or sophia-harness on the port means
no subagents.

## opencode parity (reference)

`engines/seppia/src/cli/opencode.cpp` holds the full opencode-style toolset
(`task`, todo tools, `question`, …) — but it feeds the warm-up presets and the
C++ TUI only; the served `/v1/agent` endpoints above do not use it. Do not
cite it as evidence the served agent has those tools.

## Rules

1. **Capability questions**: answer from the serving runtime's schema
   (`agent_tool_schemas` / `tools_schema`), never from docs, memory, or
   `opencode.cpp`. If unsure which runtime is up, check the port.
2. **Missing capability**: say it is missing in the current runtime and name
   the runtime that has it (e.g. subagents → `agentd.py` only).
3. **Browser work**: follow the `sophia-browser` skill (delegation rule).
4. Skill loaders scan `~/.config/sophia-code/skills`, `~/.config/njn/skills`,
   `<workspace>/.sophia/skills`, `<workspace>/.njn/skills` — this file lives in
   the repo at `.njn/skills/agent-capabilities/` and is symlinked user-wide.