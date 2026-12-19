use std::env;
use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Role {
    #[default]
    User,
    Assistant,
    Info,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct SubToolLine {
    pub name: String,
    #[serde(default)]
    pub ok: Option<bool>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub args: String,
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub expanded: bool,
    /// `task` tool call: nested subagent activity rendered under the card.
    #[serde(default)]
    pub is_sub: bool,
    #[serde(default)]
    pub sub_desc: String,
    #[serde(default)]
    pub sub_text: String,
    #[serde(default)]
    pub sub_tools: Vec<SubToolLine>,
    #[serde(default)]
    pub sub_done: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Entry {
    #[serde(default)]
    pub role: Role,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub tools: Vec<ToolCall>,
    #[serde(default)]
    pub think_open: bool,
    #[serde(default = "default_true")]
    pub tools_open: bool,
    #[serde(default)]
    pub attachments: Vec<String>,
    /// Inference footer for an assistant reply: "Build · Sophia <model> · <s>s ·
    /// <n> tok/s" (mode colored separately at render). Empty for non-assistant
    /// entries and before a reply finalizes.
    #[serde(default)]
    pub meta: String,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TabState {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub entries: Vec<Entry>,
    #[serde(default)]
    pub history: Vec<Value>,
    #[serde(default)]
    pub composer: String,
    #[serde(default)]
    pub caret: usize,
    #[serde(default)]
    pub past: Vec<String>,
    #[serde(default)]
    pub past_idx: Option<usize>,
    #[serde(default)]
    pub scroll: u16,
    // Build (tool-using agent) is the default, matching the C++ client's
    // `plan_mode = false` default; a tab missing this field loads as Build.
    #[serde(default = "default_true")]
    pub agent_mode: bool,
    #[serde(default)]
    pub pastes: Vec<String>,
    #[serde(default)]
    pub contexts: Vec<String>,
}

impl Default for TabState {
    fn default() -> Self {
        Self {
            title: String::new(),
            entries: Vec::new(),
            history: Vec::new(),
            composer: String::new(),
            caret: 0,
            past: Vec::new(),
            past_idx: None,
            scroll: 0,
            // New tabs start in Build mode (tool-using agent), like the C++
            // client's `plan_mode = false` default.
            agent_mode: true,
            pastes: Vec::new(),
            contexts: Vec::new(),
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
pub struct TabsFile {
    #[serde(default)]
    pub active: usize,
    #[serde(default)]
    pub tabs: Vec<TabState>,
}

/// Same location the C++ client uses (~/.local/share/sophia-code/tabs.json).
pub fn tabs_path() -> PathBuf {
    let home = env::var("HOME").unwrap_or_default();
    PathBuf::from(home).join(".local").join("share").join("sophia-code").join("tabs.json")
}

pub fn load_tabs() -> TabsFile {
    fs::read_to_string(tabs_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_tabs(file: &TabsFile) -> anyhow::Result<()> {
    let path = tabs_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_string_pretty(file)?)?;
    Ok(())
}


