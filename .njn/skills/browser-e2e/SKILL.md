---
name: browser-e2e
description: Run an end-to-end check in the visible shared browser until it is true. Use for any e2e verification of the sophia app/web UI (login, chat, generation, admin flows): headed window, exactly one browser instance, iterate act → snapshot → judge until the success predicate holds, evidence each step, leave the browser open.
---

# browser-e2e — visible end-to-end check until true

Companion to `sophia-browser`: that skill says how to drive the browser;
this one says how to VERIFY something with it, in the open, until it passes.

## Contract

1. **Success predicate first.** Write down what "true" means before touching
   the browser (e.g. "a music player card with an audio element is visible in
   the chat"). No predicate → no test.
2. **Exactly one browser.** Before opening anything, inventory:
   `pgrep -af "chromium --"` (main process only — children share the args),
   the harness tool's `tabs` action, and `hyprctl clients`. REUSE the
   existing instance; never launch a second one. Kill orphans you created.
   NEVER touch the owner's Chrome for Testing on CDP port 9333.
3. **Headed, shared view.** The window lives on the owner's desktop; they
   watch while you drive. The harness browser tool opens a visible Chromium
   when `SOPHIA_BROWSER_HEADLESS=0` — restart the harness with
   `tools/launch-harness.py` if it isn't. Never `--headless`.
4. **Check-until-true loop.** act → snapshot/screenshot → judge. False →
   diagnose (console errors, network, DOM state), fix what is fixable, retry.
   Keep looping until the predicate holds or you are genuinely blocked
   (credentials missing, backend down — report the block, don't spin).
   Slow flows (media generation) get minutes, not seconds: poll, don't panic.
5. **Evidence.** One screenshot per significant step into
   `docs/agent-shots/<flow>-NN.png`; one line per step in `AGENT_LOG.md`
   (`UTC | step | status | evidence`).
6. **Do not close the browser when done.** The final state stays visible for
   the owner. Killing it is a defect unless the owner asked.
7. **Report:** predicate, attempt count, wall time, evidence paths, final
   state, and what was fixed along the way.

## Session, tab & window discipline

The owner watches one window and is confused by churn, so inventory before you
act — harness `tabs`, `hyprctl clients`, `pgrep -af "chromium --"` — and reuse
what is already there:

- **Windows:** keep one. Navigate inside it; never spawn a second window.
- **Tabs:** reuse an existing tab to go somewhere. Open a new tab only when the
  owner asks, and say that you did. Never close a tab the owner opened.
- **Sessions:** logins live in the shared profile and are sticky. Do not
  navigate a logged-in tab away from its session, and do not open a context
  that drops it — to test an authenticated flow, reuse the tab that already
  holds it.
- **Announce** any tab or window you open or close, and leave the final state
  visible (rule 6).
