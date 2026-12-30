---
name: browser-e2e
description: Run an end-to-end check in a browser until it is true — headed (owner-shared view) or headless (unattended), the two running side by side on separate profiles. Use for any e2e verification of the sophia app/web UI (login, chat, generation, admin flows).
---

# browser-e2e — end-to-end check until true

Companion to `sophia-browser`: that skill says how to drive a browser;
this one says how to VERIFY something with it, in the open, until it passes.
Both modes are first-class and may run side by side.

## Modes

| mode | when | how |
|---|---|---|
| **headed** (default) | owner may watch / co-use | harness browser tool with `SOPHIA_BROWSER_HEADLESS=0` — restart via `tools/launch-harness.py` if unset; the window lives on the owner's desktop; confirm with `hyprctl clients` before claiming it is open |
| **headless** | unattended probes, screenshot-only checks, batch runs | harness tool as-is (headless is its default), one-shot `sophia browser run <url> --headless --screenshot P`, or a dedicated probe chromium (own `--user-data-dir` + CDP port, `--headless=new`) |

The owner's preference always wins: the moment they say they are watching or
want to co-use, switch to headed. Headless runs clean up what they launched;
headed runs never close the browser when done.

## Seeing: frames and SPAs

- `snapshot` reads the top document **and appends each child frame's text**
  (via the sophia-agent bridge). If the output says `frames: (bridge
  unavailable …)` or `(none beyond the top document)`, your read is
  top-document only — never conclude absence from it.
- Cross-origin iframes are invisible to top-document `eval` too
  (`contentDocument === null`). See/act inside a frame with the bridge:
  `{"action":"agent","op":"frames"}` lists frames (url/title);
  `{"action":"agent","op":"exec","frame":"<url-substring>", …}` acts inside
  that frame: `"js"` evaluates (subject to page CSP — on strict pages it
  fails with an `unsafe-eval` error), `"selector"`+`"value"` types,
  `"selector"` alone clicks, `"limit"` alone reads the frame's text.
  Prefer text/click/type over `js` — they work under any CSP.
- If `agent` calls hang or answer "install request … pending", the bridge SW
  is dormant: open any page (even the harness wake URL) to wake it. Do NOT
  approve a force-reinstall when the extension is already loaded.
- "Not in snapshot" ≠ "not on the page". Before reporting an element missing,
  scan every frame — and dump the surrounding DOM (`body.innerHTML.slice`)
  instead of repeating the same blind read.
- Build every eval/agent payload as a heredoc file + `curl --data @file`;
  inline-escaping JS into shell args is a losing battle.

## Headed E2E playbook (owner watching, cross-origin surfaces)

The weak spot, written down so it is never re-derived:

1. **Classify the surface first.** `document.querySelector('iframe')` +
   `contentDocument === null` → cross-origin frame: top-doc `eval`/`snapshot`
   are blind there, forever. Only two instruments reach it: the bridge
   (`agent exec`) and **pixel input**.
2. **Pixel strategy (frame-agnostic).** `screenshot` → read the PNG with
   vision → `click_xy {x,y}` in CSS pixels (verify 1:1: png width ==
   `innerWidth` at dpr 1) → `insert_text` (goes to whatever is focused) →
   `press_key Enter`. **Verify each beat with a fresh screenshot**; a click
   that "succeeded" but changed nothing is a miss, not a success.
3. **Focus is not guaranteed by a click.** If `insert_text` lands but the
   composer stays empty, the click missed the field (overlays, iframes with
   their own scroll). Fall back to the bridge: `exec {frame, selector, value}`
   types via the isolated world — CSP-immune, origin-immune.
4. **Bridge liveness.** `frames: []` or a hang means the worker's registry is
   stale (worker restarted; content scripts only re-register on load — the
   shipped content script now re-registers every 10s, but a page loaded
   before that fix stays invisible until reload). Reload the page; never
   approve a reinstall when the extension is already loaded.
5. **Iframe staleness → reload the iframe, don't debug in place.** When a
   frame's DOM or registry disagrees with what the screen shows (selector
   NO_MATCH, empty/stale `frames`, UI out of sync), the cheapest correct move
   is a reload of that frame, in escalating order of bluntness:
   - bridge alive: `exec {frame, js: "location.reload()"}` (blocked only by a
     CSP that forbids unsafe-eval);
   - same-origin frame from the top doc: `f.contentWindow.location.reload()`;
   - always available: reload the top page — every child frame reloads and
     re-registers with the bridge in one move.
   Then re-list `frames` and re-run the failed step once. Iterating through
   reloads beats re-deriving state; a confused frame is almost always a stale
   frame.
6. **Patience + evidence.** Renders take 1–4 min (model cold start). Poll on
   a fixed interval, screenshot at every beat into `docs/agent-shots/`, and
   write ledger lines to `AGENT_LOG.md`. "Nothing visible yet" is not failure
   before the patience window expires.
7. **Never close the headed browser at the end.** The owner watches it.
8. **CPU discipline for new canvas animations:** throttle (~30fps), cap live
   states, cache computed styles per frame — an unthrottled matrix across
   streaming-rebuilt cards spiked a renderer to 670% CPU once.

## Side by side

- **Never share a profile directory** — chromium's SingletonLock rejects the
  second instance. The harness tool owns `/tmp/sophia-browser-shared` (or
  `SOPHIA_BROWSER_PROFILE`); probe instances get their own dir, e.g.
  `/tmp/opencode/probe-profile`.
- **Inventory before launching anything**: `pgrep -af "chromium --"` (main
  processes), the harness `tabs` action, `hyprctl clients`. REUSE what exists;
  never launch a second browser for the same purpose.
- **Off-limits**: the owner's own browser, Chrome for Testing on CDP 9333,
  probe instances you did not create. Kill only orphans you created.
- Label each instance in the ledger by mode + purpose
  ("headed: image-gen e2e", "headless: login-wall probe").

## Contract (both modes)

1. **Success predicate first.** Write down what "true" means before touching
   the browser (e.g. "a music-player card with an audio element is visible in
   the chat"). No predicate → no test.
2. **Exactly one browser per purpose.** Reuse the existing instance; navigate
   inside it.
3. **Check-until-true loop.** act → snapshot/screenshot → judge. False →
   diagnose (console errors, network, DOM state), fix what is fixable, retry.
   Keep looping until the predicate holds or you are genuinely blocked
   (credentials missing, backend down — report the block, don't spin).
4. **Slow flows get minutes, not seconds**: media generation gets polled,
   patiently (8+ minutes is normal). Don't panic.
5. **Evidence.** One screenshot per significant step into
   `docs/agent-shots/<flow>-NN.png`; one line per step in `AGENT_LOG.md`
   (`UTC | step | status | evidence`).
6. **Report:** predicate, attempt count, wall time, evidence paths, final
   state, and what was fixed along the way.

## Session, tab & window discipline (headed runs)

The owner watches one window and is confused by churn, so inventory before you
act — and reuse what is already there:

- **Windows:** keep one. Navigate inside it; never spawn a second window.
- **Tabs:** reuse an existing tab to go somewhere. Open a new tab only when
  the owner asks, and say that you did. Never close a tab the owner opened.
- **Sessions:** logins live in the shared profile and are sticky. Do not
  navigate a logged-in tab away from its session, and do not open a context
  that drops it — to test an authenticated flow, reuse the tab that already
  holds it.
- **Announce** any tab or window you open or close, and leave the final state
  visible.
- **Click by live rect, never remembered pixels.** Layouts shift (composer
  growth, panel toggles, wrapped text). At click time, query the target
  element's `getBoundingClientRect()` and click its center; then verify the
  effect (state change in the DOM — composer emptied, message in chat), not
  merely that a click dispatched. A dispatched click proves nothing.

## Surfaces

- Harness browser tool: `POST /v1/browser/tool` — actions
  `open/snapshot/click/type/eval/screenshot/tabs/close/agent`; stateful across
  calls. Screenshots land in `$SOPHIA_BROWSER_SHOTS` (default
  `/tmp/sophia-browser-shots`) — copy them into `docs/agent-shots/`.
- One-shot: `sophia browser run <url> [--screenshot P] [--headless] [--w N] [--h N]`.
- Driving details and gotchas: see the `sophia-browser` skill.