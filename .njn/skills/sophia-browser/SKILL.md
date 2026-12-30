---
name: sophia-browser
description: Drive sophia's managed Chromium (sophia-browserd) — open URLs, scrape text/links, click/type forms, run JS, screenshot, and test web UIs. Use for ANY browser or visual-web task: inspecting a page, capturing screenshot evidence, filling a form, checking a deployed site, or web automation.
---

# Sophia browser — managed Chromium, used well

Sophia bundles a lazy, package-managed Chromium (`sophia-browserd`). Nothing is
downloaded until you ask, and a system browser is reused when one exists. There
are two surfaces; pick the one that fits the job.

## Rule: always delegate browser work to a subagent

Whenever you open or drive the browser — `open`, `snapshot`, `click`, `type`,
`eval`, `screenshot`, or `sophia browser run` — do NOT run it inline in the
main session. Spawn a subagent (the `subagent` tool, agent type `general`) and
hand it the browser task; the subagent returns the artifact (saved PNG path,
page text, selector results) and the main session stays clean. This applies to
every browser invocation, including one-shot screenshots. The subagent prompt
must include: the exact browser surface to use (harness `browser` tool via
`POST /v1/browser/tool`, or the `sophia` CLI), the URL or actions, and where to
save output.

## Standing rule: shared viewing (owner, 2026-12-28)

Browser work is a shared activity: the owner watches the window on the
desktop while the agent drives it. Therefore:

- Launch HEADED — never `--headless`. The harness browser tool opens a
  visible Chromium when `SOPHIA_BROWSER_HEADLESS=0`; restart the harness
  with `tools/launch-harness.py` (repo root), which sets that plus the
  display vars, so the window lands on the owner's session.
- Do NOT close the browser when a task ends; leave it running so the owner
  can inspect and co-use it.
- Screenshot each significant step to `docs/agent-shots/` so the owner can
  review the trail after the fact.

## Surface A — the `browser` tool (you, the agent)

CDP-driven and stateful across calls. `action` values:

| action | does |
|---|---|
| `open {url}` | navigate, wait for ready, return title |
| `snapshot` | page text + top links + readyState + **child-frame texts** (bridge) — cheapest way to read a page; if frames are listed as unavailable, your read is top-doc only |
| `click {selector}` / `type {selector,text}` | interact |
| `click_xy {x,y}` / `insert_text {text}` / `press_key {key}` | **pixel input** — CDP Input events, frame-agnostic: clicks/keys whatever is rendered at those viewport coords (cross-origin iframes included). `insert_text` goes to the focused element. Verify with a screenshot; coords are CSS px (1:1 with the PNG at dpr 1) |
| `eval {expression}` | run JS, return its JSON value |
| `screenshot` | PNG into `SOPHIA_BROWSER_SHOTS` (default `/tmp/sophia-browser-shots`) |
| `tabs` / `close` | list targets / kill the browser |
| `agent {op}` | persistent bridge: `exec`/`frames` (cross-frame DOM), `remember`/`recall`/`forget`/`notes`/`journal` (memory). Use `exec` with `frame` for anything inside an iframe — top-doc `eval`/`click`/`type` cannot cross origins |

## Surface B — the `sophia` CLI (one-shots & setup)

```
sophia install headless|browser   # fetch Chromium (resumable); browser pulls headless
sophia use headless|browser       # persist the default launch mode
sophia browser status             # what's installed + which binary resolves
sophia browser run <url> [--screenshot P] [--headless] [--w N] [--h N]   # open, shoot, exit
```

## Using it well

1. **Confirm a browser exists first.** `sophia browser status` shows what
   resolves. If nothing: `sophia install browser` (headed) or `headless` (small).
   Resolution order is `$SOPHIA_BROWSERD_EXEC` → managed install → system
   chromium/chrome, so a machine that already has a browser downloads nothing.
2. **Read before acting.** `open` → `snapshot` to get real selectors and text.
   Never guess a CSS selector; pull it from `snapshot` or `eval`.
3. **Prefer `snapshot` over `screenshot`.** Snapshot is text + links — cheaper,
   needs no vision, enough for scraping/verification. Use `screenshot` only when
   you need pixels (layout, visual regression, "does it look right").
4. **Iterate in the browser — headless by default, headed when the user watches.**
   When you want to debug or iterate against a live page, the priority goto is
   the browser itself (open → snapshot/eval/click → re-run), not static
   guessing: headless for fast unattended iteration, scraping, and screenshots.
   But when the user wants to see the actual live work in the browser — said
   now, or at any point in the session — that preference wins: launch headed
   (`sophia use browser`, `sophia browser run` without `--headless`, or
   `SOPHIA_BROWSER_HEADLESS=0` for the harness tool) and stay headed until they
   say otherwise. Listen for it every turn; the headed window must be confirmed
   really on the desktop (item 10) before you claim it is open.
5. **Attached browsers are origin-gated.** With `SOPHIA_BROWSER_CDP_URL` pointed
   at a foreign browser, `open` enforces `SOPHIA_BROWSER_ALLOW` (default
   `127.0.0.1,localhost`). Your own headless instance is a sandbox and is not gated.
6. **Use the agent bridge for multi-step flows.** `agent {op:exec}` reaches into
   iframes; `remember`/`notes` persist across turns.
7. **Verify what you claim.** After a `screenshot`, actually look at the image
   (open or attach it) — never assert what you didn't inspect. Cite the saved path.
8. **Keep co-use sessions headed.**
9. **Multi-step browser work wears the observable-work harness.** Before the
   first click of any multi-step browser task: post a plan of ≤7 bullets,
   append one `AGENT_LOG.md` ledger line per step (`UTC | step | status |
   evidence`), keep visual evidence under `docs/agent-shots/<step>.png`, and
   end every turn with a STATUS block. `observable-work` owns this; this skill
   defers to it.
10. **Click by live rect, never remembered pixels.** Layouts shift (composer
    growth, panel toggles, wrapped text). At click time, query the target
    element's `getBoundingClientRect()` and click its center; then verify the
    effect (state change in the DOM — composer emptied, message in chat), not
    merely that a click dispatched. A dispatched click proves nothing. Non-headless paths already exist:
   `sophia browser serve` / `sophia browser run` launch headed whenever mode is
   `browser` (serve.rs:17-18), and the harness `browser` tool opts into a
   visible window with `SOPHIA_BROWSER_HEADLESS=0` (browser.rs:415-420). Headless
   is for unattended scraping only. When a human should watch or co-use, launch
   headed and confirm the window is really on the desktop (e.g. `hyprctl clients`
   shows it) before claiming it is open.

## Recipes

```bash
sophia browser run https://example.com --screenshot /tmp/shot.png --headless
sophia install headless && sophia use headless     # automated headless setup
sophia browser status                              # inventory
```

Agent sequence: `{action:open,url:…}` → `{action:snapshot}` →
`{action:click,selector:…}` → `{action:screenshot}`.

## Notes & gotchas

- State lives in `~/.local/share/sophia-browserd/` (resumable downloads, mode,
  installs). Delete it to start clean.
- The `browser` tool launches its own headless chromium with the `sophia-agent`
  extension baked in. It finds chromium via `$SOPHIA_BROWSER_BIN` or PATH — it does
  **not** automatically use sophia-browserd's managed download. To point the tool
  at the managed build, set `SOPHIA_BROWSER_BIN` to the binary `sophia browser
  status` resolves.
- CfT zips keep their nested layout (icudtl.dat beside the binary); don't lift the
  binary alone.
- `SOPHIA_BROWSER_HEADLESS` / `SOPHIA_BROWSERD_HEADLESS` force headless for a run.