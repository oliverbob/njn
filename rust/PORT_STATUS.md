# sophia-rs feature port status

Porting the C++ `sophia` client (tools/sophia_code.cpp + tools/sophon/) to Rust.
Legend: ✅ in Rust · 🚧 partial · ⬜ not yet · each wave verified with `cargo build`
+ a pty smoke test (`/tmp/tui_drive.py`).

## Core loop

- ✅ headless `-p` one-shot (stdout clean, reasoning→stderr)
- ✅ line REPL (piped stdin fallback)
- ✅ TUI: transcript / composer / status bar
- ✅ chat streaming (`/v1/chat/completions` SSE)
- ✅ agent streaming (`/v1/agent` SSE: turn/delta/tool_call/tool_result/error/done)
- ✅ Ctrl-C cancels in-flight stream (partial reply kept)
- ✅ tool activity cards + click-to-expand result
- ✅ wheel / PgUp / PgDn scroll, sticky-bottom follow

## Waves in progress

- ✅ **A** tabs: tab bar, per-tab state, new/close/switch, tabs.json persistence
- ✅ **B** rendering: markdown-lite (bold/italic/code/fences), syntax colors,
  collapsible Thought, collapsible tool groups, URL click, copy pill,
  jump-to-latest, Tab/Enter keyboard selection
- ✅ **C** composer: plan/build mode (Shift+Tab), undo/redo, paste chips
- ✅ **D** commands: /status /models+picker /connect /webui /rename /share /undo
  /redo /compact; composer-clear bug fixed
- ✅ **E** polish: code-block collapse (click header), /editor, AI session
  titles (background chat call → tab title)
- ✅ **F** mic/whisper (F9: arecord → whisper CLI → transcript at caret),
  @-mentions (menu + `<path>` expansion + missing report), /settings panel
  (verbosity / compact knobs / contexts add+delete), ctx-token HUD from
  agent usage events
- ✅ **G** attachments (file:/imagefile:/clip: chips, click to open/copy),
  /skills (SKILL.md frontmatter scan), /save + `--resume` session files;
  `/add` is subsumed by the settings panel's add-context row

## C++ parity notes

- C++ keeps `~/.local/share/sophia-code/tabs.json` (tabs) and `sessions/` (/save);
  config stays `~/.config/sophia-code/config.json` (already shared).
- C++ `/compact` asks the model for a recap and inserts a `compact` role message;
  Rust will mirror that (chat call → recap entry + history reset).