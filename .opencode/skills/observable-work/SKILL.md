---
name: observable-work
description: Work visibly in this repo — plan, progress ledger, screenshot evidence via browser, STATUS blocks, two-person checkpoints, and screenshot cleanup on completion. Use for any multi-step task in this workspace.
---

# Observable work

A human is watching from another session and cannot see your terminal.
Make your work observable and escalate honestly.

## During work

1. Plan first: post a plan of <=7 bullets before editing.
2. Ledger: append one line per meaningful step to `AGENT_LOG.md` at repo root:
   `UTC time | step | status | evidence`
   Evidence = command run + result summary, or a screenshot path.
3. Visual evidence: when a change touches anything user-visible, capture it:
   - browser tools (`browser_navigate` / `browser_screenshot`) if available;
   - else `sophia browser run <url> --screenshot <path>`;
   - else any headless chromium screenshot command.
   Save under `docs/agent-shots/<step>.png`; reference it in the ledger and reply.
4. Verify each step with the narrowest relevant check
   (tests, `migrate:status`, `route:list`, …) and record the summary.
5. End every turn with a STATUS block:
   `DONE / IN PROGRESS / BLOCKED / NEEDS-HUMAN` + next action + shot links.

## Checkpoints — the two of us check

Post `CHECKPOINT:` and WAIT before:

- destructive or irreversible DB/schema ops (drop, truncate, lossy migration)
- touching `.env`, credentials, deploy config, CI, or production
- adding external services, API keys, or paid resources
- inferring a product/UX decision you were not told
- the same fix failing twice
- anything needing a login you lack credentials for

Format: what I found / what I plan / options A-B / my recommendation /
what I need from you. Then stop.

## Completion + cleanup

- When the task is DONE and confirmed by the human: delete `docs/agent-shots/`
  (screenshots are transient evidence) and say "screenshots cleaned".
- Keep `AGENT_LOG.md` unless told otherwise.
- Never leave screenshot files behind after completion.

## Rules

- Never block silently: if waiting, say WAITING and on what.
- Keep replies short; detail lives in the ledger and screenshots.
- Work longer than ~10 min? Split into steps, STATUS between them.