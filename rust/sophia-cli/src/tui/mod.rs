mod draw;
mod md;
mod state;
mod aux;
mod theme;

use anyhow::Result;
use serde_json::{json, Value};

use crate::client::Client;
use crate::config::Config;
use state::{Entry, Role, SubToolLine, TabState, ToolCall};

const HELP: &str = "/exit /clear /agent on|off /model <name> /settings /help — Ctrl-C cancels, Ctrl-D quits, Ctrl-T new tab, Ctrl-W close tab, Shift-Left/Right switch tabs, F9 voice input";

#[derive(Clone, Copy, PartialEq)]
enum MicMode {
    Idle,
    Recording,
    Transcribing,
}

const VERBOSITY_LADDER: [&str; 5] = ["", "low", "medium", "high", "max"];
const COMPACT_IN_LADDER: [i64; 6] = [0, 4096, 8192, 16384, 32768, 131072];
const COMPACT_OUT_LADDER: [i64; 6] = [512, 1024, 2048, 4096, 4096, 8192];

enum Evt {
    Chat(Value),
    Agent { name: String, value: Value },
    Error(String),
    Notice(String),
    Models(Vec<String>),
    /// Startup fetch: adopt/announce, never opens the picker.
    ModelList(Vec<String>),
    Compact(String),
    Title(String),
    Transcript(String),
    End,
}


#[derive(Default)]
struct Picker {
    items: Vec<String>,
    query: String,
    sel: usize,
}

impl Picker {
    fn filtered(&self) -> Vec<(usize, &String)> {
        self.items
            .iter()
            .enumerate()
            .filter(|(_, id)| {
                self.query.is_empty()
                    || id.to_lowercase().contains(&self.query.to_lowercase())
            })
            .collect()
    }
}

#[derive(Clone, Default)]
struct Snap {
    entries: Vec<Entry>,
    history: Vec<Value>,
}

/// Expand `[paste N]` chips back into their stored text.
fn expand_pastes(text: &str, pastes: &[String]) -> String {
    let mut out = String::new();
    let mut rest = text;
    loop {
        let Some(pos) = rest.find("[paste ") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 7..];
        let Some(close) = after.find(']') else {
            out.push_str(after);
            break;
        };
        let idx: usize = after[..close].trim().parse().unwrap_or(usize::MAX);
        if let Some(p) = pastes.get(idx) {
            // Image chips expand to a placeholder; the bytes ride along as a
            // multimodal part (see submit). Text chips expand inline.
            if p.starts_with("IMG:") {
                out.push_str("[image]");
            } else {
                out.push_str(p);
            }
        }
        rest = &after[close + 1..];
    }
    out
}

pub struct App {
    cfg: Config,
    client: Client,
    tabs: Vec<TabState>,
    active: usize,
    entries: Vec<Entry>,
    history: Vec<Value>,
    composer: String,
    caret: usize,
    past: Vec<String>,
    past_idx: Option<usize>,
    scroll: u16,
    agent_mode: bool,
    busy: bool,
    blink: bool,
    status: String,
    quit: bool,
    closed: bool,
    assistant_buf: String,
    /// When the in-flight stream started, for the tok/s inference footer.
    stream_start: Option<std::time::Instant>,
    /// Char count of the in-flight prompt, for the context-token tally.
    stream_prompt: usize,
    cancel_tx: Option<tokio::sync::mpsc::UnboundedSender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
    evt_tx: tokio::sync::mpsc::UnboundedSender<Evt>,
    total_lines: usize,
    /// Screen column where the transcript/composer content begins (left margin),
    /// so column-based hit regions map correctly.
    content_x: usize,
    visible_h: usize,
    /// Width (cols) the transcript was last rendered at. The mouse hit-test
    /// must re-render at this exact width, not an estimate: a different width
    /// wraps lines differently, shifting every click onto the wrong row.
    transcript_w: usize,
    /// When set, the next frame pins this transcript line (absolute index) to
    /// this screen row (0-based) instead of bottom-anchoring, so a click
    /// toggle expands/collapses in place rather than jumping the view. The
    /// draw consumes (takes) it once.
    pending_anchor: Option<(usize, usize)>,
    term_w: u16,
    term_h: u16,
    selectable_ids: Vec<draw::SelId>,
    sel: Option<draw::SelId>,
    undo_stack: Vec<Snap>,
    redo_stack: Vec<Snap>,
    pastes: Vec<String>,
    picker: Option<Picker>,
    collapsed_code: std::collections::HashSet<u64>,
    mic_mode: MicMode,
    mic_pid: Option<u32>,
    mic_start: Option<std::time::Instant>,
    ctx_tokens: u64,
    ctx_max: u64,
    mention_open: bool,
    mention_sel: usize,
    mention_cands: Vec<String>,
    mention_dismissed_on: String,
    settings_open: bool,
    settings_sel: usize,
    settings_add: bool,
    settings_add_buf: String,
}

impl App {
    fn new(
        cfg: Config,
        evt_tx: tokio::sync::mpsc::UnboundedSender<Evt>,
        initial_history: Vec<Value>,
    ) -> Result<Self> {
        let client = Client::new(&cfg.url)?;
        let mut file = state::load_tabs();
        if file.tabs.is_empty() {
            file.tabs.push(TabState::default());
        }
        let active = file.active.min(file.tabs.len() - 1);
        let mut app = Self {
            cfg,
            client,
            tabs: file.tabs,
            active,
            entries: Vec::new(),
            history: initial_history,
            composer: String::new(),
            caret: 0,
            past: Vec::new(),
            past_idx: None,
            scroll: 0,
            agent_mode: false,
            busy: false,
            blink: true,
            status: String::new(),
            quit: false,
            closed: true,
            assistant_buf: String::new(),
            stream_start: None,
            stream_prompt: 0,
            cancel_tx: None,
            task: None,
            evt_tx,
            total_lines: 0,
            visible_h: 0,
            transcript_w: 0,
            pending_anchor: None,
            content_x: 0,
            term_w: 80,
            term_h: 24,
            selectable_ids: Vec::new(),
            sel: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            pastes: Vec::new(),
            picker: None,
            collapsed_code: std::collections::HashSet::new(),
            mic_mode: MicMode::Idle,
            mic_pid: None,
            mic_start: None,
            ctx_tokens: 0,
            ctx_max: 1_048_576,
            mention_open: false,
            mention_sel: 0,
            mention_cands: Vec::new(),
            mention_dismissed_on: String::new(),
            settings_open: false,
            settings_sel: 0,
            settings_add: false,
            settings_add_buf: String::new(),
        };
        app.restore_active();
        Ok(app)
    }

    fn snapshot_active(&mut self) {
        let tab = &mut self.tabs[self.active];
        tab.entries = std::mem::take(&mut self.entries);
        tab.history = std::mem::take(&mut self.history);
        tab.composer = std::mem::take(&mut self.composer);
        tab.caret = self.caret;
        tab.past = std::mem::take(&mut self.past);
        tab.past_idx = self.past_idx;
        tab.scroll = self.scroll;
        tab.agent_mode = self.agent_mode;
        tab.pastes = std::mem::take(&mut self.pastes);
    }

    fn restore_active(&mut self) {
        let tab = self.tabs[self.active].clone();
        self.entries = tab.entries;
        self.history = tab.history;
        self.composer = tab.composer;
        self.caret = tab.caret;
        self.past = tab.past;
        self.past_idx = tab.past_idx;
        self.scroll = tab.scroll;
        self.agent_mode = tab.agent_mode;
        self.pastes = tab.pastes.clone();
        self.busy = false;
        self.status.clear();
        self.closed = true;
        self.assistant_buf.clear();
        self.cancel_tx = None;
        self.task = None;
        self.sel = None;
        self.selectable_ids.clear();
    }

    fn toggle_sel(&mut self, sel: draw::SelId) {
        match sel {
            draw::SelId::Tool(ei, ti) => {
                if let Some(tool) =
                    self.entries.get_mut(ei).and_then(|en| en.tools.get_mut(ti))
                {
                    tool.expanded = !tool.expanded;
                }
            }
            draw::SelId::Thought(ei) => {
                if let Some(en) = self.entries.get_mut(ei) {
                    en.think_open = !en.think_open;
                }
            }
            draw::SelId::Group(ei) => {
                if let Some(en) = self.entries.get_mut(ei) {
                    en.tools_open = !en.tools_open;
                }
            }
        }
    }

    fn picker_key(&mut self, k: &crossterm::event::KeyEvent) {
        use crossterm::event::KeyCode;
        match k.code {
            KeyCode::Esc => self.picker = None,
            KeyCode::Enter => {
                let picked: Option<String> = match self.picker.as_ref() {
                    Some(p) => {
                        let f = p.filtered();
                        f.get(p.sel.min(f.len().saturating_sub(1)))
                            .map(|(_, id)| id.to_string())
                    }
                    None => None,
                };
                self.picker = None;
                if let Some(id) = picked {
                    self.info(&format!("model: {id}"));
                    self.cfg.model = id;
                    let _ = self.cfg.save();
                }
            }
            KeyCode::Backspace => {
                if let Some(p) = self.picker.as_mut() {
                    p.query.pop();
                    p.sel = 0;
                }
            }
            KeyCode::Up => {
                if let Some(p) = self.picker.as_mut() {
                    p.sel = p.sel.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                if let Some(p) = self.picker.as_mut() {
                    let n = p.filtered().len();
                    p.sel = (p.sel + 1).min(n.saturating_sub(1));
                }
            }
            KeyCode::Char(c) => {
                if let Some(p) = self.picker.as_mut() {
                    p.query.push(c);
                    p.sel = 0;
                }
            }
            _ => {}
        }
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(Snap {
            entries: self.entries.clone(),
            history: self.history.clone(),
        });
        self.redo_stack.clear();
    }

    fn undo(&mut self) {
        if let Some(snap) = self.undo_stack.pop() {
            self.redo_stack.push(Snap {
                entries: self.entries.clone(),
                history: self.history.clone(),
            });
            self.entries = snap.entries;
            self.history = snap.history;
        }
    }

    fn redo(&mut self) {
        if let Some(snap) = self.redo_stack.pop() {
            self.undo_stack.push(Snap {
                entries: self.entries.clone(),
                history: self.history.clone(),
            });
            self.entries = snap.entries;
            self.history = snap.history;
        }
    }

    fn handle_paste(&mut self, s: &str) {
        if s.trim().is_empty() {
            // Empty/whitespace bracketed paste: the terminal tried to paste but
            // the clipboard most likely holds an image (not text), so nothing
            // came through. Fetch the clipboard directly so image pastes work
            // via the terminal's paste shortcut too.
            self.paste_from_clipboard();
            return;
        }
        if s.chars().count() > 200 {
            self.push_paste_chip(s.to_string());
        } else {
            let i = self.byte_at(self.caret);
            self.composer.insert_str(i, s);
            self.caret += s.chars().count();
        }
    }

    /// Push a paste payload as a `[paste N]` chip at the caret (C++ parity:
    /// images and text both become chips; a full chip store falls back to
    /// inline text). Guarantees a separating space after the chip.
    fn push_paste_chip(&mut self, payload: String) {
        if self.pastes.len() >= 30 {
            let i = self.byte_at(self.caret);
            self.composer.insert_str(i, &payload);
            self.caret += payload.chars().count();
            return;
        }
        let idx = self.pastes.len();
        self.pastes.push(payload);
        let chip = format!("[paste {idx}]");
        let i = self.byte_at(self.caret);
        self.composer.insert_str(i, &chip);
        self.caret += chip.chars().count();
        let count = self.composer.chars().count();
        let next_is_space = self.caret < count
            && matches!(
                self.composer[self.byte_at(self.caret)..].chars().next(),
                Some(' ') | Some('\n')
            );
        if !next_is_space {
            let i = self.byte_at(self.caret);
            self.composer.insert(i, ' ');
            self.caret += 1;
        }
    }

    /// Ctrl+V / Shift+V: keyboard-initiated paste. Prefer a clipboard image
    /// (screenshots get a chip), fall back to clipboard text.
    fn paste_from_clipboard(&mut self) {
        if let Some(img) = image_from_clipboard() {
            self.push_paste_chip(img);
            return;
        }
        if let Some(text) = text_from_clipboard() {
            let mut t = text.replace("\r", "\n");
            while t.ends_with('\n') {
                t.pop();
            }
            if !t.is_empty() {
                self.push_paste_chip(t);
            }
        }
    }

    fn switch_tab(&mut self, idx: usize) {
        if idx == self.active || idx >= self.tabs.len() {
            return;
        }
        self.snapshot_active();
        self.active = idx;
        self.restore_active();
    }

    fn new_tab(&mut self) {
        self.snapshot_active();
        self.tabs.push(TabState::default());
        self.active = self.tabs.len() - 1;
        self.restore_active();
    }

    fn close_tab(&mut self) {
        // Closing the only remaining tab exits the app. (We don't remove it
        // here: the quit path snapshots/saves the active tab, which would
        // panic on an empty tab list.)
        if self.tabs.len() <= 1 {
            self.quit = true;
            return;
        }
        self.tabs.remove(self.active);
        self.active = self.active.min(self.tabs.len() - 1);
        self.restore_active();
    }

    /// Close a specific tab (the × button), keeping the active tab sensible.
    fn close_tab_at(&mut self, idx: usize) {
        if idx >= self.tabs.len() {
            return;
        }
        // Closing the only remaining tab exits the app (see close_tab).
        if self.tabs.len() <= 1 {
            self.quit = true;
            return;
        }
        self.tabs.remove(idx);
        if idx < self.active {
            self.active -= 1;
        } else if self.active >= self.tabs.len() {
            self.active = self.tabs.len() - 1;
        }
        self.restore_active();
    }

    fn byte_at(&self, caret: usize) -> usize {
        self.composer
            .char_indices()
            .nth(caret)
            .map(|(i, _)| i)
            .unwrap_or(self.composer.len())
    }

    fn clamp_scroll(&mut self) {
        let max = self.total_lines.saturating_sub(self.visible_h) as u16;
        self.scroll = self.scroll.min(max);
    }

    fn scroll_by(&mut self, delta: i64) {
        let next = self.scroll as i64 + delta;
        self.scroll = next.max(0) as u16;
        self.clamp_scroll();
    }

    fn recall(&mut self, dir: i64) {
        if self.past.is_empty() {
            return;
        }
        let n = self.past.len();
        let idx = match (dir < 0, self.past_idx) {
            (true, Some(i)) => i.saturating_sub(1),
            (true, None) => n - 1,
            (false, Some(i)) => {
                if i + 1 >= n {
                    self.past_idx = None;
                    self.composer.clear();
                    self.caret = 0;
                    return;
                }
                i + 1
            }
            (false, None) => return,
        };
        self.past_idx = Some(idx);
        self.composer = self.past[idx].clone();
        self.caret = self.composer.chars().count();
    }

    fn ensure_assistant(&mut self) -> &mut Entry {
        let reuse = matches!(self.entries.last(), Some(e) if e.role == Role::Assistant) && !self.closed;
        if !reuse {
            self.entries
                .push(Entry { role: Role::Assistant, ..Default::default() });
            self.closed = false;
        }
        self.entries.last_mut().expect("entry pushed")
    }

    fn info(&mut self, text: &str) {
        self.entries
            .push(Entry { role: Role::Info, text: text.to_string(), ..Default::default() });
    }

    fn cancel(&mut self) {
        if let Some(tx) = self.cancel_tx.take() {
            let _ = tx.send(());
        }
        self.busy = false;
        self.status.clear();
        self.info("(cancelled)");
    }

    fn submit(&mut self) -> Result<()> {
        // Scan paste chips in the raw composer BEFORE expansion: images become
        // multimodal data-URIs plus an on-disk copy (imagefile: attachment);
        // text chips become clip: attachments.
        let mut imgs: Vec<String> = Vec::new();
        let mut attachments: Vec<String> = Vec::new();
        {
            let composer = self.composer.trim().to_string();
            let pdir = paste_dir();
            let _ = std::fs::create_dir_all(&pdir);
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut img_n = 0;
            let mut scan = composer.as_str();
            while let Some(pos) = scan.find("[paste ") {
                let after = &scan[pos + 7..];
                let close = after.find(']').unwrap_or(after.len());
                if let Ok(idx) = after[..close].trim().parse::<usize>() {
                    if let Some(p) = self.pastes.get(idx) {
                        if let Some(rest) = p.strip_prefix("IMG:") {
                            if let Some(c) = rest.find(':') {
                                let mime = &rest[..c];
                                let b64 = &rest[c + 1..];
                                imgs.push(format!("data:{mime};base64,{b64}"));
                                let ext = if mime == "image/jpeg" { "jpg" } else { "png" };
                                let path = pdir.join(format!("img-{ts}-{img_n}.{ext}"));
                                if std::fs::write(&path, b64_decode(b64)).is_ok() {
                                    attachments.push(format!("imagefile:{}", path.display()));
                                }
                                img_n += 1;
                            }
                        } else {
                            attachments.push(format!("clip:{p}"));
                        }
                    }
                }
                scan = &after[close.min(after.len())..];
            }
        }
        let input = expand_pastes(self.composer.trim(), &self.pastes)
            .trim()
            .to_string();
        if input.is_empty() {
            return Ok(());
        }
        self.composer.clear();
        self.pastes.clear();
        self.caret = 0;
        self.push_undo();
        if let Some(cmd) = input.strip_prefix('/') {
            return self.command(cmd);
        }
        let mut missing = Vec::new();
        let expanded = aux::expand_mentions(&input, &mut missing);
        if !missing.is_empty() {
            self.info(&format!("mentions not found: {}", missing.join(", ")));
        }
        // @mentions become file: attachments (paste-chip attachments were
        // collected at the top of submit, before the composer was cleared).
        for tok in input.split_whitespace() {
            if let Some(p) = tok.strip_prefix('@') {
                if !p.is_empty() && !attachments.contains(&format!("file:{p}")) {
                    attachments.push(format!("file:{p}"));
                }
            }
        }
        self.past.push(expanded.clone());
        self.past_idx = None;
        self.entries.push(Entry {
            role: Role::User,
            text: expanded,
            attachments,
            ..Default::default()
        });
        if self.tabs[self.active].title.is_empty() {
            let client = self.client.clone();
            let tx = self.evt_tx.clone();
            let first: String = input.chars().take(400).collect();
            tokio::spawn(async move {
                let body = json!({
                    "stream": false,
                    "messages": [{
                        "role": "user",
                        "content": format!(
                            "Generate a 2-4 word session title for a conversation \
                             starting with: {first}. Reply with only the title."
                        )
                    }]
                });
                if let Ok(t) = client.chat_oneshot(&body).await {
                    let t = t.trim().trim_matches('"').to_string();
                    if !t.is_empty() {
                        let _ = tx.send(Evt::Title(t));
                    }
                }
            });
        }
        self.scroll = 0;
        self.closed = false;
        self.assistant_buf.clear();
        if self.agent_mode {
            self.start_agent(&input)
        } else {
            self.start_chat(&input, &imgs)
        }
    }

    fn command(&mut self, cmd: &str) -> Result<()> {
        let (name, arg) = match cmd.split_once(' ') {
            Some((n, a)) => (n, a),
            None => (cmd, ""),
        };
        match name {
            "exit" | "quit" => self.quit = true,
            "clear" => {
                self.entries.clear();
                self.history.clear();
            }
            "agent" => {
                self.agent_mode = arg.trim() == "on";
                self.info(&format!("agent mode: {}", if self.agent_mode { "on" } else { "off" }));
            }
            "model" => {
                self.cfg.model = arg.trim().to_string();
                self.cfg.save()?;
                self.info(&format!("model: {}", if self.cfg.model.is_empty() { "(server default)" } else { &self.cfg.model }));
            }
            "help" => self.info(HELP),
            "settings" => {
                self.settings_open = true;
                self.settings_sel = 0;
            }
            "skills" => {
                let home = std::env::var("HOME").unwrap_or_default();
                let cwd = std::env::current_dir().unwrap_or_default();
                let mut dirs: Vec<std::path::PathBuf> = Vec::new();
                if !home.is_empty() {
                    dirs.push(std::path::Path::new(&home).join(".config/sophia-code/skills"));
                    dirs.push(std::path::Path::new(&home).join(".config/njn/skills"));
                }
                dirs.push(cwd.join(".sophia/skills"));
                dirs.push(cwd.join(".njn/skills"));
                let mut found: Vec<String> = Vec::new();
                for d in &dirs {
                    let Ok(rd) = std::fs::read_dir(d) else { continue };
                    for e in rd.flatten() {
                        if found.len() >= 24 {
                            break;
                        }
                        let Ok(txt) = std::fs::read_to_string(e.path().join("SKILL.md")) else { continue };
                        let mut name = e.file_name().to_string_lossy().to_string();
                        let mut desc = String::new();
                        let mut in_fm = false;
                        for line in txt.lines() {
                            if line.trim() == "---" {
                                in_fm = !in_fm;
                                continue;
                            }
                            if in_fm {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim() == "name" {
                                        name = v.trim().to_string();
                                    } else if k.trim() == "description" {
                                        desc = v.trim().to_string();
                                    }
                                }
                            }
                        }
                        found.push(format!("  {name}  {desc}"));
                    }
                }
                if found.is_empty() {
                    self.info("no skills found");
                } else {
                    for f in found {
                        self.info(&f);
                    }
                }
            }
            "save" => {
                let dir = std::env::var("HOME")
                    .map(|h| {
                        std::path::PathBuf::from(h)
                            .join(".local/share/sophia-code/sessions")
                    })
                    .unwrap_or_else(|_| std::path::PathBuf::from("sessions"));
                let _ = std::fs::create_dir_all(&dir);
                let path = if arg.is_empty() {
                    let nanos = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    dir.join(format!("{nanos}.json"))
                } else {
                    std::path::PathBuf::from(arg)
                };
                let body = json!({ "url": self.cfg.url, "messages": self.history });
                match std::fs::write(&path, serde_json::to_string_pretty(&body).unwrap_or_default()) {
                    Ok(_) => self.info(&format!(
                        "saved {} — resume with: sophia-rs --resume {}",
                        path.display(),
                        path.display()
                    )),
                    Err(e) => self.info(&format!("could not write {}: {e}", path.display())),
                }
            }
            "status" => {
                let client = self.client.clone();
                let tx = self.evt_tx.clone();
                tokio::spawn(async move {
                    match client.get_json("/v1/stats").await {
                        Ok(v) => {
                            let pretty = serde_json::to_string_pretty(&v)
                                .unwrap_or_default();
                            let _ = tx.send(Evt::Notice(pretty));
                        }
                        Err(e) => {
                            let _ = tx.send(Evt::Error(format!("stats: {e:#}")));
                        }
                    }
                });
            }
            "models" => {
                let client = self.client.clone();
                let tx = self.evt_tx.clone();
                tokio::spawn(async move {
                    match client.get_json("/v1/models").await {
                        Ok(v) => {
                            let ids: Vec<String> = v
                                .get("data")
                                .and_then(Value::as_array)
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|m| {
                                            m.get("id")
                                                .and_then(Value::as_str)
                                                .map(String::from)
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let _ = tx.send(Evt::Models(ids));
                        }
                        Err(e) => {
                            let _ = tx.send(Evt::Error(format!("models: {e:#}")));
                        }
                    }
                });
            }
            "connect" => {
                if !arg.trim().is_empty() {
                    self.cfg.url = arg.trim().to_string();
                    let _ = self.cfg.save();
                }
                self.client = Client::new(&self.cfg.url)?;
                let client = self.client.clone();
                let tx = self.evt_tx.clone();
                let url = self.cfg.url.clone();
                tokio::spawn(async move {
                    match client.get_json("/v1/models").await {
                        Ok(_) => {
                            let _ = tx.send(Evt::Notice(format!("connected to {url}")));
                        }
                        Err(_) => {
                            let _ = tx.send(Evt::Error(format!("not reachable: {url}")));
                        }
                    }
                });
            }
            "webui" => {
                let mut url = self.cfg.url.clone();
                if let Some(rest) = url.strip_prefix("http://0.0.0.0") {
                    url = format!("http://localhost{rest}");
                }
                open_url(&url);
                self.info(&format!("opening {url}"));
            }
            "rename" => {
                if arg.trim().is_empty() {
                    self.info("usage: /rename <title>");
                } else {
                    self.tabs[self.active].title = arg.trim().to_string();
                    let _ = state::save_tabs(&state::TabsFile {
                        active: self.active,
                        tabs: self.tabs.clone(),
                    });
                    self.info(&format!("renamed: {}", arg.trim()));
                }
            }
            "share" => {
                let mut tr = String::new();
                for e in &self.entries {
                    if e.role == state::Role::User || e.role == state::Role::Assistant {
                        tr.push_str(&format!("{}\n\n", e.text));
                    }
                }
                if tr.is_empty() {
                    self.info("nothing to share");
                } else {
                    copy_to_clipboard(&tr);
                    self.info("transcript copied to clipboard");
                }
            }
            "undo" => self.undo(),
            "redo" => self.redo(),
            "editor" => {
                let path = std::env::temp_dir().join(format!(
                    "sophia-input-{}.txt",
                    std::process::id()
                ));
                if std::fs::write(&path, &self.composer).is_ok() {
                    let ed = std::env::var("EDITOR").unwrap_or_else(|_| "vi".into());
                    let _ = std::process::Command::new(&ed).arg(&path).status();
                    if let Ok(txt) = std::fs::read_to_string(&path) {
                        self.composer = txt;
                        self.caret = self.composer.chars().count();
                    }
                }
            }
            "compact" => {
                let client = self.client.clone();
                let tx = self.evt_tx.clone();
                let history = self.history.clone();
                tokio::spawn(async move {
                    let mut body = json!({ "stream": false });
                    body["messages"] = serde_json::to_value(&history).unwrap_or_default();
                    if let Some(arr) = body["messages"].as_array_mut() {
                        arr.push(json!({
                            "role": "user",
                            "content": "Summarize this conversation in under 200 words, \
                                        preserving decisions and open questions."
                        }));
                    }
                    match client.chat_oneshot(&body).await {
                        Ok(summary) => {
                            let _ = tx.send(Evt::Compact(summary));
                        }
                        Err(e) => {
                            let _ = tx.send(Evt::Error(format!("compact: {e:#}")));
                        }
                    }
                });
            }
            other => self.info(&format!("unknown command: /{other}")),
        }
        Ok(())
    }

    fn start_chat(&mut self, input: &str, imgs: &[String]) -> Result<()> {
        self.stream_prompt = input.chars().count();
        // Multimodal content array when images are attached (the server parses
        // image_url parts, OpenAI-compatible); otherwise a plain string.
        let content = if imgs.is_empty() {
            json!(input)
        } else {
            let mut arr = vec![json!({ "type": "text", "text": input })];
            for uri in imgs {
                arr.push(json!({ "type": "image_url", "image_url": { "url": uri } }));
            }
            json!(arr)
        };
        self.history.push(json!({ "role": "user", "content": content }));
        let mut body = json!({ "stream": true });
        body["messages"] = serde_json::to_value(&self.history)?;
        if !self.cfg.model.is_empty() {
            body["model"] = json!(self.cfg.model);
        }
        if !self.cfg.verbosity.is_empty() {
            body["reasoning_effort"] = json!(self.cfg.verbosity);
        }
        self.spawn(body, false)
    }

    fn start_agent(&mut self, input: &str) -> Result<()> {
        self.stream_prompt = input.chars().count();
        // Remember this turn so later requests carry it. The engine appends
        // `task` as the final user message, so the wire history must stop
        // before the current input (otherwise it would appear twice).
        self.history.push(json!({ "role": "user", "content": input }));
        let mut body = json!({
            "task": input,
            "workspace": std::env::current_dir()?,
            "max_turns": 16,
        });
        if !self.cfg.verbosity.is_empty() {
            body["effort"] = json!(self.cfg.verbosity);
        }
        if self.history.len() > 1 {
            body["history"] = serde_json::to_value(&self.history[..self.history.len() - 1])?;
        }
        self.spawn(body, true)
    }

    fn spawn(&mut self, body: Value, agent: bool) -> Result<()> {
        let (cancel_tx, mut cancel_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let client = self.client.clone();
        let evt_tx = self.evt_tx.clone();
        let handle = tokio::spawn(async move {
            let result = if agent {
                let tx = evt_tx.clone();
                let fut = client.agent_stream(&body, move |name, value| {
                    let _ = tx.send(Evt::Agent { name: name.to_string(), value: value.clone() });
                    Ok(())
                });
                tokio::select! {
                    r = fut => r,
                    _ = cancel_rx.recv() => Ok(()),
                }
            } else {
                let tx = evt_tx.clone();
                let fut = client.chat_stream(&body, move |_name, value| {
                    let _ = tx.send(Evt::Chat(value.clone()));
                    Ok(())
                });
                tokio::select! {
                    r = fut => r,
                    _ = cancel_rx.recv() => Ok(()),
                }
            };
            if let Err(e) = result {
                let _ = evt_tx.send(Evt::Error(format!("{e:#}")));
            }
            let _ = evt_tx.send(Evt::End);
        });
        self.busy = true;
        self.status = if agent { "agent…" } else { "thinking…" }.to_string();
        self.stream_start = Some(std::time::Instant::now());
        self.cancel_tx = Some(cancel_tx);
        self.task = Some(handle);
        Ok(())
    }

    fn apply(&mut self, evt: Evt) {
        match evt {
            Evt::Chat(v) => {
                if let Some(t) = v.pointer("/choices/0/delta/reasoning_content").and_then(Value::as_str) {
                    self.ensure_assistant().reasoning.push_str(t);
                }
                if let Some(t) = v.pointer("/choices/0/delta/content").and_then(Value::as_str) {
                    self.ensure_assistant().text.push_str(t);
                    self.assistant_buf.push_str(t);
                }
            }
            Evt::Agent { name, value } => match name.as_str() {
                "delta" => {
                    if let Some(t) = value.get("reasoning").and_then(Value::as_str) {
                        self.ensure_assistant().reasoning.push_str(t);
                    }
                    if let Some(t) = value.get("content").and_then(Value::as_str) {
                        self.ensure_assistant().text.push_str(t);
                        self.assistant_buf.push_str(t);
                    }
                }
                "turn" => {
                    self.entries.push(Entry { role: Role::Assistant, ..Default::default() });
                    self.closed = false;
                }
                "tool_call" => {
                    let name = value.get("name").and_then(Value::as_str).unwrap_or("?").to_string();
                    let args = value.get("arguments").and_then(Value::as_str).unwrap_or("").to_string();
                    let is_sub = name == "task";
                    let sub_desc = if is_sub {
                        serde_json::from_str::<Value>(&args).ok()
                            .and_then(|a| a.get("description").and_then(Value::as_str).map(str::to_string))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let tool = ToolCall { name, args, is_sub, sub_desc, ..Default::default() };
                    self.ensure_assistant().tools.push(tool);
                }
                "tool_result" => {
                    if let Some(t) = self.entries.last_mut().and_then(|e| e.tools.last_mut()) {
                        t.ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
                        t.result = value.get("output").and_then(Value::as_str).map(str::to_string);
                        t.done = true;
                    }
                }
                "sub_start" | "sub_delta" | "sub_tool_call" | "sub_tool_result" | "sub_done" => {
                    let tool = self.entries.last_mut()
                        .and_then(|e| e.tools.iter_mut().rev().find(|t| t.is_sub && !t.sub_done));
                    if let Some(tool) = tool {
                        match name.as_str() {
                            "sub_start" => {
                                if tool.sub_desc.is_empty() {
                                    tool.sub_desc = value.get("description").and_then(Value::as_str)
                                        .unwrap_or("").to_string();
                                }
                            }
                            "sub_delta" => {
                                if value.get("kind").and_then(Value::as_str) == Some("content") {
                                    if let Some(text) = value.get("text").and_then(Value::as_str) {
                                        tool.sub_text.push_str(text);
                                        if tool.sub_text.len() > 8000 {
                                            let mut cut = tool.sub_text.len() - 8000;
                                            while cut < tool.sub_text.len()
                                                && !tool.sub_text.is_char_boundary(cut) {
                                                cut += 1;
                                            }
                                            tool.sub_text = tool.sub_text[cut..].to_string();
                                        }
                                    }
                                }
                            }
                            "sub_tool_call" => tool.sub_tools.push(SubToolLine {
                                name: value.get("name").and_then(Value::as_str).unwrap_or("?").to_string(),
                                ok: None,
                            }),
                            "sub_tool_result" => {
                                let tool_name = value.get("name").and_then(Value::as_str).unwrap_or("");
                                let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
                                if let Some(line) = tool.sub_tools.iter_mut().rev()
                                    .find(|l| l.ok.is_none() && l.name == tool_name) {
                                    line.ok = Some(ok);
                                }
                            }
                            _ => tool.sub_done = true, // sub_done
                        }
                    }
                }
                "error" => {
                    let msg = value.get("message").and_then(Value::as_str).unwrap_or("unknown");
                    self.info(&format!("error: {msg}"));
                }
                "workspace_changed" => {
                    if let Some(ws) = value.get("workspace").and_then(Value::as_str) {
                        self.info(&format!("workspace → {ws}"));
                    }
                }
                "usage" => {
                    if let Some(t) = value.get("total_tokens").and_then(Value::as_u64) {
                        self.ctx_tokens = t;
                    }
                }
                _ => {}
            },
            Evt::Error(msg) => self.info(&format!("error: {msg}")),
            Evt::Notice(msg) => self.info(&msg),
            Evt::Models(ids) => {
                self.picker = Some(Picker {
                    items: ids,
                    query: String::new(),
                    sel: 0,
                });
            }
            Evt::ModelList(ids) => {
                if self.cfg.model.is_empty() {
                    self.cfg.model = ids[0].clone();
                    self.info(&format!("model: {} (auto — /models to switch)", self.cfg.model));
                } else if !ids.iter().any(|m| m == &self.cfg.model) {
                    self.info(&format!(
                        "note: '{}' is not in the server's list ({} offered)",
                        self.cfg.model,
                        ids.len()
                    ));
                }
            }
            Evt::Compact(summary) => {
                self.history = vec![json!({
                    "role": "user",
                    "content": format!("[context recap] {summary}")
                })];
                self.assistant_buf.clear();
                self.info("compacted context");
            }
            Evt::Title(t) => {
                self.tabs[self.active].title = t;
            }
            Evt::Transcript(t) => {
                self.mic_mode = MicMode::Idle;
                let i = self.byte_at(self.caret);
                self.composer.insert_str(i, &t);
                self.caret += t.chars().count();
            }
            Evt::End => {
                self.busy = false;
                self.cancel_tx = None;
                self.closed = true;
                let text = std::mem::take(&mut self.assistant_buf);
                let gen = text.chars().count() / 4; // ~tokens (chars/4), C++ parity
                if !text.is_empty() {
                    self.history.push(json!({ "role": "assistant", "content": text }));
                }
                // Fold this turn's prompt + reply into the context-token tally
                // that the footer reports (C++ stream_finalize parity).
                self.ctx_tokens += (self.stream_prompt / 4 + gen) as u64;
                // Inference footer on the last assistant reply: mode · model ·
                // elapsed · tok/s (C++ stream_finalize parity).
                if let Some(start) = self.stream_start.take() {
                    let el = start.elapsed().as_secs_f64();
                    if let Some(e) = self
                        .entries
                        .iter_mut()
                        .rev()
                        .find(|e| e.role == Role::Assistant)
                    {
                        let model = if self.cfg.model.is_empty() {
                            "qwen4-dflash"
                        } else {
                            self.cfg.model.as_str()
                        };
                        let mode = if self.agent_mode { "Build" } else { "Plan" };
                        let tps = if el > 0.0 { gen as f64 / el } else { 0.0 };
                        e.meta = format!("{mode} · Sophia {model} · {:.0}s · {tps:.1} tok/s", el);
                    }
                }
            }
        }
    }

    fn key(&mut self, k: &crossterm::event::KeyEvent) {
        use crossterm::event::{KeyCode, KeyModifiers};
        if self.picker.is_some() {
            self.picker_key(k);
            return;
        }
        if self.settings_key(k) {
            return;
        }
        if self.mention_key(k) {
            return;
        }
        if k.code == crossterm::event::KeyCode::F(9) {
            self.mic_toggle();
            return;
        }
        match k.code {
            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                // Ctrl-C: cancel an in-flight generation; otherwise clear the
                // composer; quit when idle with nothing typed. Matches the C++
                // TUI, where ctrl-c clears the input and quits if it's empty.
                if self.busy {
                    self.cancel();
                } else if !self.composer.is_empty() {
                    self.push_undo();
                    self.composer.clear();
                    self.caret = 0;
                } else {
                    self.quit = true;
                }
            }
            KeyCode::Char('d') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.composer.is_empty() {
                    self.quit = true;
                }
            }
            KeyCode::Char('t') if k.modifiers.contains(KeyModifiers::CONTROL) => self.new_tab(),
            KeyCode::Char('w') if k.modifiers.contains(KeyModifiers::CONTROL) => self.close_tab(),
            KeyCode::BackTab => {
                self.agent_mode = !self.agent_mode;
                self.info(&format!(
                    "mode: {}",
                    if self.agent_mode {
                        "build (agent tools)"
                    } else {
                        "plan (chat)"
                    }
                ));
            }
            KeyCode::Char('z') if k.modifiers.contains(KeyModifiers::CONTROL) => self.undo(),
            KeyCode::Char('y') if k.modifiers.contains(KeyModifiers::CONTROL) => self.redo(),
            KeyCode::Char('Z') if k.modifiers.contains(KeyModifiers::CONTROL) => self.redo(),
            // Ctrl+V / Ctrl+Shift+V: fetch the clipboard (image first, then
            // text), matching the C++ Key::Paste behavior. Requiring CONTROL
            // (not SHIFT) keeps plain v/V typing intact.
            KeyCode::Char('v') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                self.paste_from_clipboard();
            }
            KeyCode::Char('V') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                self.paste_from_clipboard();
            }
            KeyCode::Tab => {
                if self.selectable_ids.is_empty() {
                    self.sel = None;
                } else {
                    let next = match self.sel {
                        None => 0,
                        Some(s) => self
                            .selectable_ids
                            .iter()
                            .position(|x| *x == s)
                            .map_or(0, |i| (i + 1) % self.selectable_ids.len()),
                    };
                    self.sel = self.selectable_ids.get(next).copied();
                }
            }
            KeyCode::Enter => {
                if !self.busy {
                    if self.composer.is_empty() {
                        if let Some(sel) = self.sel {
                            self.toggle_sel(sel);
                        }
                    } else {
                        let _ = self.submit();
                    }
                }
            }
            KeyCode::Backspace => {
                if self.caret > 0 {
                    let i = self.byte_at(self.caret - 1);
                    let n = self.composer[i..].chars().next().map_or(1, |c| c.len_utf8());
                    self.composer.drain(i..i + n);
                    self.caret -= 1;
                }
            }
            KeyCode::Delete => {
                let count = self.composer.chars().count();
                if self.caret < count {
                    let i = self.byte_at(self.caret);
                    let n = self.composer[i..].chars().next().map_or(1, |c| c.len_utf8());
                    self.composer.drain(i..i + n);
                }
            }
            KeyCode::Left if k.modifiers.contains(KeyModifiers::ALT) => {
                let idx = if self.active == 0 { self.tabs.len() - 1 } else { self.active - 1 };
                self.switch_tab(idx);
            }
            KeyCode::Left if k.modifiers.contains(KeyModifiers::SHIFT) => {
                let idx = if self.active == 0 { self.tabs.len() - 1 } else { self.active - 1 };
                self.switch_tab(idx);
            }
            KeyCode::Left => self.caret = self.caret.saturating_sub(1),
            KeyCode::Right if k.modifiers.contains(KeyModifiers::ALT) => {
                let idx = (self.active + 1) % self.tabs.len();
                self.switch_tab(idx);
            }
            KeyCode::Right if k.modifiers.contains(KeyModifiers::SHIFT) => {
                let idx = (self.active + 1) % self.tabs.len();
                self.switch_tab(idx);
            }
            KeyCode::Right => {
                let count = self.composer.chars().count();
                self.caret = (self.caret + 1).min(count);
            }
            KeyCode::Home => self.caret = 0,
            KeyCode::End => self.caret = self.composer.chars().count(),
            KeyCode::PageUp => self.scroll_by(self.visible_h.max(1) as i64),
            KeyCode::PageDown => self.scroll_by(-(self.visible_h.max(1) as i64)),
            KeyCode::Up => self.recall(-1),
            KeyCode::Down => self.recall(1),
            KeyCode::Char(c) => {
                let i = self.byte_at(self.caret);
                self.composer.insert(i, c);
                self.caret += 1;
            }
            _ => {}
        }
        self.refresh_mention();
    }

    fn mouse(&mut self, m: &crossterm::event::MouseEvent) {
        use crossterm::event::{MouseButton, MouseEventKind};
        match m.kind {
            MouseEventKind::ScrollUp => self.scroll_by(3),
            MouseEventKind::ScrollDown => self.scroll_by(-3),
            MouseEventKind::Down(MouseButton::Left) => {
                if m.row == 0 {
                    let (_, hits) = draw::tab_bar(&self.tabs, self.active, self.busy);
                    let col = m.column as usize;
                    for (start, end, hit) in hits {
                        if col >= start && col < end {
                            match hit {
                                draw::TabHit::Label(i) => self.switch_tab(i),
                                draw::TabHit::Close(i) => self.close_tab_at(i),
                                draw::TabHit::Plus => self.new_tab(),
                            }
                            break;
                        }
                    }
                    return;
                }
                // Use the transcript's real height (kept in sync by draw) so the
                // clicked screen row maps to the right line — term_h-5 was off by
                // the tab bar + footer, making every click hit land 2 rows high.
                let th = self.visible_h;
                // m.row == 0 is the tab bar (handled above); clicks past the
                // transcript (composer/footer) are not hit targets.
                if (m.row as usize) >= 1 && (m.row as usize) <= th {
                    // Re-render at the exact width the transcript was drawn at,
                    // so line wrapping (and the click->row mapping) matches.
                    let width = if self.transcript_w > 0 {
                        self.transcript_w
                    } else {
                        self.term_w.saturating_sub(2) as usize
                    };
                    let render = draw::render_lines(self, width);
                    let start = render.lines.len().saturating_sub(th + self.scroll as usize);
                    let idx = start + (m.row as usize - 1);
                    // Pin the clicked row so the toggle that follows expands or
                    // collapses in place; draw() consumes this anchor once.
                    self.pending_anchor = Some((idx, m.row as usize - 1));
                    if let Some((_, ei, ti)) = render.tool_hits.iter().find(|(l, _, _)| *l == idx) {
                        if let Some(tool) =
                            self.entries.get_mut(*ei).and_then(|e| e.tools.get_mut(*ti))
                        {
                            tool.expanded = !tool.expanded;
                        }
                    } else if let Some((_, ei)) =
                        render.thought_hits.iter().find(|(l, _)| *l == idx)
                    {
                        if let Some(en) = self.entries.get_mut(*ei) {
                            en.think_open = !en.think_open;
                        }
                    } else if let Some((_, ei)) =
                        render.group_hits.iter().find(|(l, _)| *l == idx)
                    {
                        if let Some(en) = self.entries.get_mut(*ei) {
                            en.tools_open = !en.tools_open;
                        }
                    } else if let Some((_, url)) =
                        render.link_hits.iter().find(|(l, _)| *l == idx)
                    {
                        open_url(url);
                    } else if let Some((_, ei)) =
                        render.copy_hits.iter().find(|(l, _)| *l == idx)
                    {
                        let text = self
                            .entries
                            .get(*ei)
                            .map(|e| e.text.clone())
                            .unwrap_or_default();
                        copy_to_clipboard(&text);
                        self.info("copied to clipboard");
                    } else if let Some((_, hash)) =
                        render.code_hits.iter().find(|(l, _)| *l == idx)
                    {
                        if !self.collapsed_code.insert(*hash) {
                            self.collapsed_code.remove(hash);
                        }
                    } else if let Some(hit) = render
                        .attach_hits
                        .iter()
                        .find(|(r, _, _, c0, l)| {
                            // m.column is a screen column; attach hit regions are
                            // relative to the content's left margin.
                            let col = (m.column as usize).saturating_sub(self.content_x);
                            *r == idx && col >= *c0 && col < *c0 + *l
                        })
                    {
                        let att = self
                            .entries
                            .get(hit.1)
                            .and_then(|e| e.attachments.get(hit.2))
                            .cloned();
                        if let Some(a) = att {
                            if let Some(p) = a.strip_prefix("file:") {
                                open_path(p);
                            } else if let Some(p) = a.strip_prefix("imagefile:") {
                                open_path(p);
                            } else if let Some(c) = a.strip_prefix("clip:") {
                                copy_to_clipboard(c);
                                self.info("copied attachment to clipboard");
                            }
                        }
                    } else if render.jump_line == Some(idx) {
                        self.scroll = 0;
                    }
                }
            }
            _ => {}
        }
    }
}

fn open_url(url: &str) {
    for bin in ["xdg-open", "open"] {
        let ok = std::process::Command::new(bin)
            .arg(url)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            break;
        }
    }
}

fn open_path(p: &str) {
    let mut esc = String::new();
    for ch in p.chars() {
        if ch == '\'' {
            esc.push_str("'\\''");
        } else {
            esc.push(ch);
        }
    }
    let cmd = format!("xdg-open '{esc}' >/dev/null 2>&1 || open '{esc}' >/dev/null 2>&1");
    let _ = std::process::Command::new("sh").arg("-c").arg(cmd).status();
}

fn copy_to_clipboard(text: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    const CANDIDATES: [(&str, &[&str]); 4] = [
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["-b"]),
        ("pbcopy", &[]),
    ];
    for (bin, args) in CANDIDATES {
        if let Ok(mut child) =
            Command::new(bin).args(args).stdin(Stdio::piped()).spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            return;
        }
    }
}

/// Base64-encode binary data (clipboard images).
fn b64_encode(input: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    let mut i = 0;
    while i + 2 < input.len() {
        let a = input[i];
        let b = input[i + 1];
        let c = input[i + 2];
        out.push(T[(a >> 2) as usize] as char);
        out.push(T[(((a << 4) | (b >> 4)) & 63) as usize] as char);
        out.push(T[(((b << 2) | (c >> 6)) & 63) as usize] as char);
        out.push(T[(c & 63) as usize] as char);
        i += 3;
    }
    match input.len() - i {
        1 => {
            let a = input[i];
            out.push(T[(a >> 2) as usize] as char);
            out.push(T[((a << 4) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let a = input[i];
            let b = input[i + 1];
            out.push(T[(a >> 2) as usize] as char);
            out.push(T[(((a << 4) | (b >> 4)) & 63) as usize] as char);
            out.push(T[((b << 2) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Base64-decode; skips padding and invalid characters.
fn b64_decode(input: &str) -> Vec<u8> {
    let val = |c: u8| -> Option<i64> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as i64),
            b'a'..=b'z' => Some((c - b'a') as i64 + 26),
            b'0'..=b'9' => Some((c - b'0') as i64 + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::new();
    let mut acc: i64 = 0;
    let mut bits = 0;
    for &c in input.as_bytes() {
        if let Some(v) = val(c) {
            acc = (acc << 6) | v;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((acc >> bits) & 0xFF) as u8);
            }
        }
    }
    out
}

/// Paste text from the system clipboard: Wayland first, then X11/other fallbacks.
fn text_from_clipboard() -> Option<String> {
    const CANDIDATES: [(&str, &[&str]); 4] = [
        ("wl-paste", &[]),
        ("xclip", &["-selection", "clipboard", "-o"]),
        ("xsel", &["--clipboard", "--output"]),
        ("pbpaste", &[]),
    ];
    for (bin, args) in CANDIDATES {
        if let Ok(out) = std::process::Command::new(bin).args(args).output() {
            if out.status.success() {
                return Some(String::from_utf8_lossy(&out.stdout).into_owned());
            }
        }
    }
    None
}

/// Keyboard-initiated paste only: fetch a clipboard image as `IMG:<mime>:<base64>`.
fn image_from_clipboard() -> Option<String> {
    const CANDIDATES: [(&str, &[&str], &str); 4] = [
        ("wl-paste", &["--type", "image/png"], "image/png"),
        ("wl-paste", &["--type", "image/jpeg"], "image/jpeg"),
        (
            "xclip",
            &["-selection", "clipboard", "-t", "image/png", "-o"],
            "image/png",
        ),
        (
            "xclip",
            &["-selection", "clipboard", "-t", "image/jpeg", "-o"],
            "image/jpeg",
        ),
    ];
    for (bin, args, mime) in CANDIDATES {
        if let Ok(out) = std::process::Command::new(bin).args(args).output() {
            if out.status.success() && !out.stdout.is_empty() && out.stdout.len() <= 16 * 1024 * 1024
            {
                return Some(format!("IMG:{mime}:{}", b64_encode(&out.stdout)));
            }
        }
    }
    None
}

/// Directory for on-disk copies of pasted images, so a sent message can
/// reference them later via `imagefile:` attachments.
fn paste_dir() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    std::path::PathBuf::from(home).join(".config/sophia-code/pastes")
}

pub async fn run(cfg: Config) -> Result<()> {
    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::unbounded_channel::<Evt>();
    let mut initial_history: Vec<Value> = Vec::new();
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--resume") {
        if let Some(path) = args.get(pos + 1) {
            if let Ok(v) = serde_json::from_str::<Value>(
                &std::fs::read_to_string(path).unwrap_or_default(),
            ) {
                if let Some(msgs) = v.get("messages").and_then(Value::as_array) {
                    initial_history = msgs.clone();
                }
            }
        }
    }
    let boot_tx = evt_tx.clone();
    let mut app = App::new(cfg, evt_tx, initial_history)?;
    // One startup models fetch: a fresh download has no model configured —
    // adopt the first one the server advertises so chat works immediately.
    // An explicitly configured model is left alone (only flagged if the
    // server no longer offers it).
    {
        let client = app.client.clone();
        tokio::spawn(async move {
            let ids: Vec<String> = match client.get_json("/v1/models").await {
                Ok(v) => v
                    .get("data")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|m| m.get("id").and_then(Value::as_str).map(String::from))
                            .collect()
                    })
                    .unwrap_or_default(),
                Err(_) => Vec::new(),
            };
            if !ids.is_empty() {
                let _ = boot_tx.send(Evt::ModelList(ids));
            }
        });
    }
    let mut terminal = ratatui::init();
    crossterm::execute!(std::io::stdout(), crossterm::event::EnableMouseCapture)?;
    crossterm::execute!(std::io::stdout(), crossterm::event::EnableBracketedPaste)?;
    let mut events = crossterm::event::EventStream::new();
    let result = run_app(&mut terminal, &mut app, &mut evt_rx, &mut events).await;
    crossterm::execute!(std::io::stdout(), crossterm::event::DisableMouseCapture)?;
    crossterm::execute!(std::io::stdout(), crossterm::event::DisableBracketedPaste)?;
    ratatui::restore();
    result
}

async fn run_app(
    terminal: &mut ratatui::Terminal<ratatui::backend::CrosstermBackend<std::io::Stdout>>,
    app: &mut App,
    evt_rx: &mut tokio::sync::mpsc::UnboundedReceiver<Evt>,
    events: &mut crossterm::event::EventStream,
) -> Result<()> {
    use tokio_stream::StreamExt;
    loop {
        terminal.draw(|f| {
            app.term_w = f.area().width;
            app.term_h = f.area().height;
            draw::draw(f, app);
        })?;
        // Fast tick while busy (smooth busy-bar / tab-spinner animation),
        // slow 500ms tick while idle (caret blink) — so there are no busy
        // redraws when nothing is happening.
        let tick = if app.busy {
            std::time::Duration::from_millis(80)
        } else {
            std::time::Duration::from_millis(500)
        };
        tokio::select! {
            maybe = evt_rx.recv() => {
                if let Some(evt) = maybe {
                    app.apply(evt);
                }
            }
            maybe_ev = events.next() => {
                match maybe_ev {
                    Some(Ok(crossterm::event::Event::Key(k)))
                        if k.kind == crossterm::event::KeyEventKind::Press => app.key(&k),
                    Some(Ok(crossterm::event::Event::Mouse(m))) => app.mouse(&m),
                    Some(Ok(crossterm::event::Event::Paste(s))) => app.handle_paste(&s),
                    _ => {}
                }
            }
            _ = tokio::time::sleep(tick) => {
                if !app.busy {
                    app.blink = !app.blink;
                }
            }
        }
        if app.quit {
            app.snapshot_active();
            let file = state::TabsFile { active: app.active, tabs: app.tabs.clone() };
            let _ = state::save_tabs(&file);
            break;
        }
    }
    Ok(())
}
