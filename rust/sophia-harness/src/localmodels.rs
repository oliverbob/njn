//! localmodels.rs — models dropped into the repo's `models/` directory.
//!
//! Whatever GGUF weights someone places under `<repo>/models/` (top level or
//! one subdirectory deep — external downloads included) are advertised by
//! /v1/models alongside whatever the configured upstream serves, so the TUI
//! and the web UI see and can select them without any server-side
//! registration. Sharded files (`X-00001-of-00002.gguf`) collapse into one
//! entry per model. Directory override: SOPHIA_MODELS_DIR (default ./models).

use serde_json::{json, Value};
use std::path::Path;

/// OpenAI-style entries for every GGUF under the models dir, sorted by id.
pub fn scan() -> Vec<Value> {
    let root = std::env::var("SOPHIA_MODELS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| Path::new("models").to_path_buf());
    let Ok(top) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = Vec::new();
    for ent in top.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_file() {
            push(&mut ids, &root, &ent.path());
        } else if ft.is_dir() {
            // one level of nesting: models/<variant>/*.gguf
            let Ok(inner) = std::fs::read_dir(ent.path()) else {
                continue;
            };
            for ient in inner.flatten() {
                let iname = ient.file_name().to_string_lossy().into_owned();
                if iname.starts_with('.') {
                    continue;
                }
                if ient.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    push(&mut ids, &root, &ient.path());
                }
            }
        }
    }
    ids.sort();
    ids.dedup();
    ids.into_iter()
        .map(|id| {
            json!({"id": id, "object": "model", "created": 0, "owned_by": "sophia-local", "source": "models/"})
        })
        .collect()
}

/// Register one file: repo-relative path, minus the .gguf extension, minus
/// any shard suffix. Non-GGUF files are ignored.
fn push(out: &mut Vec<String>, root: &Path, path: &Path) {
    if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        return;
    }
    let Some(rel) = path.strip_prefix(root).ok() else {
        return;
    };
    let mut id = rel.to_string_lossy().replace('\\', "/");
    if let Some(stripped) = id.strip_suffix(".gguf") {
        id = stripped.to_string();
    }
    id = strip_shard(&id);
    if !id.is_empty() {
        out.push(id);
    }
}

/// "Name-00001-of-00002" → "Name" (every shard collapses to the base name).
fn strip_shard(id: &str) -> String {
    let Some(of) = id.rfind("-of-") else {
        return id.to_string();
    };
    let total = &id[of + 4..];
    if total.len() != 5 || !total.bytes().all(|b| b.is_ascii_digit()) {
        return id.to_string();
    }
    let before = &id[..of];
    if before.len() < 6 {
        return id.to_string();
    }
    let (stem, idx) = before.split_at(before.len() - 6);
    if idx.starts_with('-') && idx[1..].bytes().all(|b| b.is_ascii_digit()) {
        stem.to_string()
    } else {
        id.to_string()
    }
}

/// Upstream models first, then the local `models/` entries that are not
/// already represented (matched on the full id or its trailing path segment,
/// so `UD-IQ4_XS/Qwen4-X` and an upstream `Qwen4-X` are the same model).
pub fn merge(upstream: &[Value], local: Vec<Value>) -> Value {
    let mut data: Vec<Value> = upstream.to_vec();
    let mut known: Vec<String> = upstream
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    for m in local {
        let Some(id) = m.get("id").and_then(Value::as_str) else {
            continue;
        };
        let tail = id.rsplit('/').next().unwrap_or(id);
        if known.iter().any(|k| k == id || k == tail) {
            continue;
        }
        known.push(id.to_string());
        data.push(m);
    }
    json!({"object": "list", "data": data})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_suffixes_collapse() {
        assert_eq!(strip_shard("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002"), "Qwen4-35B-A3B-UD-IQ4_XS");
        assert_eq!(strip_shard("tiny-qwen4-moe"), "tiny-qwen4-moe");
        assert_eq!(strip_shard("a-of-00002"), "a-of-00002"); // no index part
        assert_eq!(strip_shard("x-00001-of-abc"), "x-00001-of-abc"); // non-numeric total
    }

    #[test]
    fn merge_dedups_by_id_and_tail() {
        let upstream: Vec<Value> =
            serde_json::from_str(r#"[{"id":"qwen4-main"},{"id":"tiny-qwen4-moe"}]"#).unwrap();
        let local: Vec<Value> = serde_json::from_str(
            r#"[{"id":"tiny-qwen4-moe"},{"id":"UD-IQ4_XS/Qwen4-35B"},{"id":"only-local"}]"#,
        )
        .unwrap();
        let merged = merge(&upstream, local);
        let ids: Vec<&str> = merged["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["qwen4-main", "tiny-qwen4-moe", "UD-IQ4_XS/Qwen4-35B", "only-local"]);
    }
}
