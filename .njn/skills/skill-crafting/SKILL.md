---
name: skill-crafting
description: How Sophia creates new skills and where tools live — the recursive self-improvement playbook. Use when asked to create, extend, or review a skill, or when a capability gap should be closed by teaching rather than by code.
---

# Skill crafting — Sophia's recursive self-improvement

Sophia improves herself by writing skills: a skill is a directory with a
`SKILL.md` that the runtime injects into the agent's prompt on every run.
No rebuild, no restart — the next agent run picks it up.

## Skill format

```
<skill-dir>/
└── SKILL.md
```

`SKILL.md` must start with a YAML-ish frontmatter block the parsers accept
(`rust/sophia-harness/src/skills.rs`, `engines/seppia/src/serve/agent.cpp`
`parse_skill_file`):

```markdown
---
name: my-skill
description: One line — WHEN to use it. This is what the agent sees in the index.
---

Body: rules, tables, commands. Keep it short.
```

- Line 1 must be exactly `---`; `name:`/`description:` lines until the closing `---`.
- The directory name is the fallback skill name.

## Where skills live (load order)

1. `~/.config/sophia-code/skills`
2. `~/.config/njn/skills`
3. `<workspace>/.sophia/skills`
4. `<workspace>/.njn/skills`

Repo convention: canonical copy in the repo at `.njn/skills/<name>/`, then
symlink it into `~/.config/njn/skills/<name>` (always-on, like `sophia-browser`
and `agent-capabilities`) and into `.opencode/skills/<name>` for OpenCode
sessions in this workspace.

## Rules for writing a skill

- `description` = when to use it; it is the only thing indexed.
- Short. It is prompt budget, not documentation. Rules and tables, not essays.
- Never put secrets, tokens, or `.env` contents in a skill.
- A skill changes what an agent DOES, not what it CAN do. Tools come from the
  runtime's schema; if a capability is missing, say so (see `agent-capabilities`)
  — do not invent tools or claim them.

## Creating tools (code changes, not skills)

Tools live in the serving runtime's schema + dispatch:

| runtime | schema | dispatch |
|---|---|---|
| seppia `/v1/agent` | `engines/seppia/src/serve/agent.cpp` `agent_tool_schemas()` | the turn loop (`set_workspace`/`task` inline) + `agent_execute_tool()` |
| sophia-harness | `rust/sophia-harness/src/agent.rs` `tools_schema()` | the tool match in the run loop |
| agentd.py | `tools/agentd.py` `agent_tool_schemas()` | its dispatch chain |

After a tool change: build, run the runtime's tests (seppia: CPU tests +
`scripts/perf_lint.py --strict`; house rules in `engines/seppia/AGENTS.md`),
and update the `agent-capabilities` skill so the docs stay true.

## Verifying a new skill

1. It parses: line 1 `---`, `name:`/`description:` present, closing `---`.
2. It loads: skills are re-scanned per run (order above) — no restart needed.
3. It works: ask the agent a question the skill should change the answer to.