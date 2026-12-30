// Wave F support logic: mic/whisper, @-mentions, settings panel, ctx HUD.
// Lives in its own impl block for App (Rust allows multiple impl blocks).

use std::time::Instant;

use super::{App, Evt, MicMode, VERBOSITY_LADDER, COMPACT_IN_LADDER, COMPACT_OUT_LADDER};

impl App {
    /// Toggle voice input: arecord -> STT backend (sophia-stt) -> transcript at caret.
    pub fn mic_toggle(&mut self) {
        match self.mic_mode {
            MicMode::Idle => {
                match std::process::Command::new("arecord")
                    .args(["-q", "-f", "cd", "-t", "wav"])
                    .arg(&self.mic_wav_tmp())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                {
                    Ok(child) => {
                        self.mic_pid = Some(child.id());
                        self.mic_start = Some(Instant::now());
                        self.mic_mode = MicMode::Recording;
                    }
                    Err(e) => self.info(&format!("arecord unavailable: {e}")),
                }
            }
            MicMode::Recording => {
                if let Some(pid) = self.mic_pid {
                    let _ = std::process::Command::new("kill")
                        .args(["-INT", &pid.to_string()])
                        .status();
                }
                self.mic_pid = None;
                self.mic_mode = MicMode::Transcribing;
                self.spawn_whisper();
            }
            MicMode::Transcribing => {}
        }
    }

    fn mic_wav_tmp(&self) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("sophia-mic-{}.wav", std::process::id()))
    }

    fn spawn_whisper(&self) {
        let wav = self.mic_wav_tmp();
        let tx = self.evt_tx.clone();
        std::thread::spawn(move || {
            let Some(plan) = sophia_stt::resolve() else {
                let _ = tx.send(Evt::Error(
                    "no speech-to-text backend — run ./run.sh voice".into(),
                ));
                return;
            };
            let dir = wav
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf();
            let args = sophia_stt::argv(&plan, &wav, &dir, None, Some("cpu"));
            let _ = std::process::Command::new(&plan.bin)
                .args(&args)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            let txt_path = wav.with_extension("txt");
            let text = std::fs::read_to_string(&txt_path).unwrap_or_default();
            let _ = std::fs::remove_file(&txt_path);
            let _ = std::fs::remove_file(&wav);
            let trimmed = text.trim().to_string();
            if trimmed.is_empty() {
                let _ = tx.send(Evt::Error("whisper produced no transcript".into()));
            } else {
                let _ = tx.send(Evt::Transcript(trimmed));
            }
        });
    }

    /// Recompute the @-mention candidate menu from the composer's trailing token.
    pub fn refresh_mention(&mut self) {
        let before: String = self.composer.chars().take(self.caret).collect();
        let Some(at) = before.rfind('@') else {
            self.mention_open = false;
            return;
        };
        let tok: String = before[at..].chars().filter(|c| !c.is_whitespace()).collect();
        if tok.is_empty() || tok == self.mention_dismissed_on {
            self.mention_open = false;
            return;
        }
        self.mention_cands = mention_candidates(&tok[1..]);
        self.mention_open = !self.mention_cands.is_empty();
        self.mention_sel = 0;
    }

    /// Handle keys while the mention menu is open; returns true if consumed.
    pub fn mention_key(&mut self, k: &crossterm::event::KeyEvent) -> bool {
        use crossterm::event::KeyCode;
        if !self.mention_open {
            return false;
        }
        match k.code {
            KeyCode::Up => self.mention_sel = self.mention_sel.saturating_sub(1),
            KeyCode::Down => {
                let n = self.mention_cands.len();
                self.mention_sel = (self.mention_sel + 1).min(n.saturating_sub(1));
            }
            KeyCode::Enter | KeyCode::Tab => {
                if let Some(c) = self.mention_cands.get(self.mention_sel).cloned() {
                    let before: String = self.composer.chars().take(self.caret).collect();
                    if let Some(at) = before.rfind('@') {
                        let byte_at = self
                            .composer
                            .char_indices()
                            .nth(at)
                            .map(|(b, _)| b)
                            .unwrap_or(self.composer.len());
                        let repl = format!("{c} ");
                        self.composer.replace_range(byte_at..self.byte_at(self.caret), &repl);
                        self.caret += repl.chars().count();
                    }
                }
                self.mention_open = false;
                self.refresh_mention();
            }
            KeyCode::Esc => {
                let before: String = self.composer.chars().take(self.caret).collect();
                if let Some(at) = before.rfind('@') {
                    self.mention_dismissed_on =
                        before[at..].chars().filter(|ch| !ch.is_whitespace()).collect();
                }
                self.mention_open = false;
            }
            _ => return false,
        }
        true
    }

    /// Handle keys while the settings panel is open; returns true if consumed.
    pub fn settings_key(&mut self, k: &crossterm::event::KeyEvent) -> bool {
        use crossterm::event::{KeyCode, KeyModifiers};
        if !self.settings_open {
            return false;
        }
        if self.settings_add {
            match k.code {
                KeyCode::Enter => {
                    if let Ok(text) = std::fs::read_to_string(std::path::Path::new(&self.settings_add_buf)) {
                        if let Some(t) = self.tabs.get_mut(self.active) {
                            t.contexts.push(text);
                        }
                        self.info("context added");
                    } else {
                        self.info("could not read context path");
                    }
                    self.settings_add = false;
                    self.settings_add_buf.clear();
                }
                KeyCode::Esc => {
                    self.settings_add = false;
                    self.settings_add_buf.clear();
                }
                KeyCode::Backspace => {
                    self.settings_add_buf.pop();
                }
                KeyCode::Char(c) => self.settings_add_buf.push(c),
                _ => {}
            }
            return true;
        }
        let ctx_count = self
            .tabs
            .get(self.active)
            .map(|t| t.contexts.len())
            .unwrap_or(0);
        let last = 3 + ctx_count; // index of the "+ add context" row
        match k.code {
            KeyCode::Esc => self.settings_open = false,
            KeyCode::Up => self.settings_sel = self.settings_sel.saturating_sub(1),
            KeyCode::Down => {
                self.settings_sel = (self.settings_sel + 1).min(last);
            }
            KeyCode::Left | KeyCode::Right => {
                let dir = if k.code == KeyCode::Right { 1 } else { -1 };
                self.cycle_setting(dir);
            }
            KeyCode::Enter => {
                if self.settings_sel == last {
                    self.settings_add = true;
                    self.settings_add_buf.clear();
                }
            }
            KeyCode::Char('x') => {
                if self.settings_sel >= 3 && self.settings_sel < last {
                    let idx = self.settings_sel - 3;
                    if let Some(t) = self.tabs.get_mut(self.active) {
                        if idx < t.contexts.len() {
                            t.contexts.remove(idx);
                        }
                    }
                }
            }
            _ => {}
        }
        let _ = KeyModifiers::CONTROL;
        true
    }

    fn cycle_setting(&mut self, dir: i32) {
        match self.settings_sel {
            0 => {
                let cur = VERBOSITY_LADDER
                    .iter()
                    .position(|v| *v == self.cfg.verbosity.as_str())
                    .unwrap_or(0) as i32;
                let next = (cur + dir).clamp(0, VERBOSITY_LADDER.len() as i32 - 1) as usize;
                self.cfg.verbosity = VERBOSITY_LADDER[next].to_string();
            }
            1 => {
                let cur = COMPACT_IN_LADDER
                    .iter()
                    .position(|v| *v == self.cfg.compact_in)
                    .unwrap_or(0) as i32;
                let next = (cur + dir).clamp(0, COMPACT_IN_LADDER.len() as i32 - 1) as usize;
                self.cfg.compact_in = COMPACT_IN_LADDER[next];
            }
            2 => {
                let cur = COMPACT_OUT_LADDER
                    .iter()
                    .position(|v| *v == self.cfg.compact_out)
                    .unwrap_or(0) as i32;
                let next = (cur + dir).clamp(0, COMPACT_OUT_LADDER.len() as i32 - 1) as usize;
                self.cfg.compact_out = COMPACT_OUT_LADDER[next];
            }
            _ => {}
        }
        let _ = self.cfg.save();
    }
}

/// Candidates for the @-mention menu: shallow cwd listing, or a recursive
/// substring search when a query is present (capped at 200).
pub fn mention_candidates(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if query.is_empty() {
        if let Ok(rd) = std::fs::read_dir(".") {
            for e in rd.flatten().take(200) {
                out.push(format!("@{}", e.file_name().to_string_lossy()));
            }
        }
    } else {
        let mut stack = vec![std::path::PathBuf::from(".")];
        while !stack.is_empty() && out.len() < 200 {
            let dir = stack.pop().unwrap_or_default();
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else {
                        let n = e.file_name().to_string_lossy().to_string();
                        if n.to_lowercase().contains(query) {
                            out.push(format!("@{n}"));
                        }
                    }
                    if out.len() >= 200 {
                        break;
                    }
                }
            }
        }
    }
    out.sort();
    out
}

/// Expand `@path` mentions: directories append a listing block, files append
/// their contents, missing ones are reported. Mirrors sophon/session.cpp.
pub fn expand_mentions(text: &str, missing: &mut Vec<String>) -> String {
    let mut out = text.to_string();
    for tok in text.split_whitespace() {
        if !tok.starts_with('@') || tok.len() < 2 {
            continue;
        }
        let mut p = tok[1..].to_string();
        if p == "~" || p.starts_with("~/") {
            if let Ok(h) = std::env::var("HOME") {
                p = format!("{h}{}", &p[1..]);
            }
        }
        if !std::path::Path::new(&p).exists() {
            let mut q = p.clone();
            while matches!(
                q.chars().last(),
                Some('.') | Some(',') | Some(':') | Some(';') | Some('!') | Some('?')
                    | Some(')') | Some(']') | Some('}') | Some('"') | Some('\'')
            ) {
                q.pop();
            }
            if std::path::Path::new(&q).exists() {
                p = q;
            }
        }
        let path = std::path::Path::new(&p);
        if path.is_dir() {
            out.push_str(&format!("\n\n<{p}>\n```\n"));
            let mut entries = 0;
            if let Ok(rd) = std::fs::read_dir(path) {
                for e in rd.flatten() {
                    if entries >= 200 {
                        out.push_str("...[truncated]\n");
                        break;
                    }
                    entries += 1;
                    let name = e.file_name().to_string_lossy().to_string();
                    let slash = if e.path().is_dir() { "/" } else { "" };
                    out.push_str(&format!("{name}{slash}\n"));
                }
            }
            out.push_str("```\n");
        } else if path.is_file() {
            out.push_str(&format!("\n\n<{p}>\n```\n"));
            if let Ok(c) = std::fs::read_to_string(path) {
                out.push_str(&c.chars().take(65536).collect::<String>());
            }
            out.push_str("\n```\n");
        } else {
            missing.push(tok.to_string());
        }
    }
    out
}
