# Subagents (`task` tool) — implementation notes

Status: landed and smoke-tested (mock-backend E2E, 2026-12-18). Not yet run
against the real qwen4-engine backend.

**Scope — read this before promising subagents:** the `task` tool now lives in
two of the three runtimes:

- `tools/agentd.py` — yes (the original landing, smoke-tested 2026-12-18).
- seppia `/v1/agent` (`engines/seppia/src/serve/agent.cpp`) — yes, landed
  2026-12-26: synchronous child inside the parent's stream, `sub_*` events,
  `AGENT_SUBAGENT_DEPTH`/`AGENT_SUBAGENT_TURNS` caps (defaults 2/16),
  CPU-tested (`test_agent_subagent`, `test_task_schema_gating`,
  `test_subagent_disabled_by_depth`).
- Rust `sophia-harness` — **no**. A TUI/web session served by the harness
  (including the docker-sandboxed member web UI) still cannot spawn subagents;
  porting the design below into `agent.rs` is the open work.

The capability map lives in `.njn/skills/agent-capabilities/`.

Inspired by opencode's subagent tool (`packages/core/src/tool/plugin/subagent.ts`
in ~/repo/opencode): a parent agent spawns a child that works on one
self-contained task with a fresh context, and only the child's final report
comes back to the parent.

## What changed

| Piece | File | What |
|---|---|---|
| engine | `tools/agentd.py` | `task` tool, shared turn loop, `run_subagent`, `sub_*` SSE events |
| web UI | `web/index.html` | subagent card: prompt, child tool activity, child text, report |
| TUI | `rust/sophia-cli` | `ToolCall` sub fields, `sub_*` handling, subagent card in draw, REPL lines |

`tools/harness.cpp` (the no-weights fallback proxy) is untouched: its
`/v1/agent` has a smaller tool set and no `task` tool.

## Design: synchronous child, not background session

opencode runs subagents as independent background sessions: the tool returns
immediately with a sessionID, the parent is notified via
`<background-result>` messages when the child goes idle, and a `wait` tool
collects results. That needs a session bus, per-child event routing, and a
resume path.

njn's agent loop is one SSE request per run, so the child instead runs
synchronously inside the parent's `task` tool call:

- the parent loop blocks on `run_subagent()` while the child runs;
- the child's progress streams to the same SSE connection as `sub_*` events
  tagged with the parent's tool-call id, so clients can render nested
  activity under the `task` card;
- the child's final text becomes the `task` tool result, fed back to the
  parent like any other tool output.

Trade-off: no parallel children, and a long child delays the parent. Gain: no
new session machinery, cancel works for free (client disconnect cancels
parent and child together), and every existing client degrades gracefully —
an old client that ignores `sub_*` events just sees one long-running `task`
tool call.

## Protocol

New tool offered to the top-level agent (and, while depth allows, to children):

```
task {
  description: string   // short label, shown to the user
  prompt: string        // the complete task; fresh context, so it must
                        // carry everything the child needs
}
```

Events (all `sub_*` events carry `id` = the parent `task` tool-call id):

| event | payload | when |
|---|---|---|
| `sub_start` | `id, description, prompt` | child run begins |
| `sub_turn` | `id, turn` | each child model call |
| `sub_delta` | `id, kind (content\|reasoning), text` | child token stream |
| `sub_tool_call` | `id, name, arguments` | child tool invocation |
| `sub_tool_result` | `id, name, ok, output` | child tool result (truncated to `EVENT_OUTPUT_BYTES`) |
| `sub_done` | `id, ok, status, turns` | child finished; the report then arrives as the parent's normal `tool_result` for `task` |

`tool_call`/`tool_result` events also gained an `id` field (additive; clients
match by name as before).

## Caps and budgets

- **Depth**: `AGENT_SUBAGENT_DEPTH` (default 2, matching opencode's default).
  A run at depth `d` offers `task` iff `d < AGENT_SUBAGENT_DEPTH`. The top
  level is depth 0, so the default allows children and grandchildren.
- **Turns**: `AGENT_SUBAGENT_TURNS` (default 16), clamped to the parent's
  remaining `max_turns`. Children get the full summary-turn behavior on
  exhaustion.
- **Time**: the child shares the parent's deadline (no extra clock).
- **Tool-output budget**: each run (parent or child) gets its own
  `TOTAL_TOOL_RESULT_BYTES` allowance; the child's report re-enters the
  parent as a normal tool result capped by `TOOL_RESULT_BYTES`.
- **Workspace**: the child starts in the parent's current workspace but gets
  its own `AgentRun`, so a child `set_workspace` never moves the parent
  (`workspace_changed` is deliberately not forwarded for children).
- **Mode**: children inherit read-only/bash flags from the parent.

## Refactor note

The turn loop that used to live inside `handle_agent` is now
`agent_turn_loop()` — used by both the top-level run and every subagent.
Behavior preserved: compaction, tool-result budget, the tool-less summary
turn at exhaustion, `ClientGone` propagation, telemetry accumulation (now via
a `stats` dict merged into the `harness` event). Subagent decode telemetry
merges into the parent's run stats, so the web HUD tok/s covers child work
too.

## Client rendering

- **Web UI** (`web/index.html`): a `task` tool call renders as
  `⧉ subagent · <description>` with the prompt, the child's tool lines
  (`✓/✗/… name`), the child's latest text tail, and finally the report.
  `sub_*` events are matched to the last unfinished `task` card in the
  current turn.
- **TUI** (`rust/sophia-cli`): same idea — `ToolCall` carries `is_sub`,
  `sub_desc`, `sub_text` (8 KB tail), `sub_tools`, `sub_done`; draw.rs shows
  the child's tool lines and text tail under the card when expanded, and the
  report in the result body.
- **REPL** (`repl.rs`): one line per `sub_start`, dim lines for the child's
  tool calls, and a `✓/✗ subagent done (N turns)` summary. Child text deltas
  are not echoed (the parent's stream owns the terminal).

## Verification

Smoke test with a scripted mock backend (`/tmp/opencode/subagent-smoke/`):

- parent offered `task`; child **not** offered `task` at depth cap 1 (and
  offered it at the default depth 2);
- event order `tool_call → sub_turn/sub_delta/sub_done → tool_result →
  done`, all `sub_*` tagged with the parent call id;
- child report arrives to the parent as the `task` tool result and the run
  completes normally;
- the `harness` event's token count includes the child's decode tokens.

Not yet verified against the real engine: a live model actually choosing the
`task` tool, and nested (depth 2) runs end to end.