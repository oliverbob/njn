use std::env;
use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Mirrors sophon::transport::Config (tools/sophon/transport.h), so the Rust
/// client and the legacy C++ client share ~/.config/sophia-code/config.json.
#[derive(Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Config {
    pub url: String,
    pub model: String,
    /// reasoning effort: low|medium|high|max ("" = server default)
    pub verbosity: String,
    /// tokens; >0 -> auto-compact once the context exceeds it
    pub compact_in: i64,
    /// max chars for a compaction recap
    pub compact_out: i64,
    /// recently selected models, newest first
    pub recent_models: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8003".to_string(),
            model: String::new(),
            verbosity: String::new(),
            compact_in: 0,
            compact_out: 4096,
            recent_models: Vec::new(),
        }
    }
}

impl Config {
    pub fn path() -> PathBuf {
        let home = env::var("HOME")
            .or_else(|_| env::var("USERPROFILE"))
            .unwrap_or_default();
        PathBuf::from(home)
            .join(".config")
            .join("sophia-code")
            .join("config.json")
    }

    /// Load config, tolerating a missing/invalid file (legacy behavior), then
    /// apply the SOPHIA_URL env override (legacy behavior).
    pub fn load() -> Self {
        let mut cfg = Self::default();
        let raw = fs::read_to_string(Self::path()).unwrap_or_default();
        if let Ok(parsed) = serde_json::from_str::<Self>(&raw) {
            cfg = parsed;
        }
        let url_override = env::var("SOPHIA_URL").unwrap_or_default();
        if !url_override.is_empty() {
            cfg.url = url_override;
        }
        cfg
    }

    /// Persist to ~/.config/sophia-code/config.json (legacy-compatible keys).
    pub fn save(&self) -> anyhow::Result<()> {
        if let Some(parent) = Self::path().parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(Self::path(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}