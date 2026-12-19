//! The /v1/agent loop: turn-based tool use over the upstream chat API.
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::skills;
use crate::state::{with_status, State};
use crate::upstream::chat_once;

const MAX_TURNS_DEFAULT: i64 = 16;
const TIMEOUT_S: u64 = 900;
const RESULT_BYTES: usize = 4096;
const TOTAL_BYTES: usize = 256 * 1024;
/// Matches the engine's k_agent_history_max_chars (~32k tokens of prior turns).
const HISTORY_MAX_CHARS: usize = 131072;

struct ToolResult {
    ok: bool,
    output: String,
}

fn expand(p: &str) -> String {
    if p == "~" || p.starts_with("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{}{}", home, &p[1..]);
        }
    }
    p.to_string()
}

fn canon(p: &str) -> Option<PathBuf> {
    std::fs::canonicalize(p).ok()
}

fn tools_schema() -> Value {
    json!([
        {"type": "function", "function": {"name": "list_dir", "description": "List entries of a directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read a text file (max 64 KiB).",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Write a text file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "bash", "description": "Run a shell command with the workspace as cwd (10 s timeout).",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
        {"type": "function", "function": {"name": "set_workspace", "description": "Change the active workspace directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "browser", "description": "Inspect or drive a headless Chromium browser (CDP). Actions: open {url}, snapshot (page text/links), click {selector}, type {selector,text}, eval {expression}, screenshot (saves a PNG), tabs, agent {op: frames|exec|remember|recall|forget|notes|journal} for the persistent bridge (cross-frame DOM + memory), close.",
            "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["open", "snapshot", "click", "type", "eval", "screenshot", "tabs", "agent", "close"]},
                "url": {"type": "string"}, "selector": {"type": "string"}, "text": {"type": "string"}, "expression": {"type": "string"},
                "op": {"type": "string"}, "frame": {"type": "string"}, "key": {"type": "string"}, "value": {"type": "string"}, "js": {"type": "string"}},
                "required": ["action"]}}},
        {"type": "function", "function": {"name": "ssh_exec", "description": "Run a command on a remote host over ssh (BatchMode key auth; no password prompts).",
            "parameters": {"type": "object", "properties": {"host": {"type": "string"}, "command": {"type": "string"}}, "required": ["host", "command"]}}}
    ])
}

async fn run_tool(name: &str, args: &Value, ws: &Path, skill_roots: &[PathBuf]) -> ToolResult {
    if name == "set_workspace" {
        let want = expand(args.get("path").and_then(Value::as_str).unwrap_or(""));
        return match canon(&expand(&want)) {
            Some(c) if c.is_dir() => ToolResult { ok: true, output: c.to_string_lossy().into_owned() },
            _ => ToolResult { ok: false, output: format!("not a directory: {want}") },
        };
    }
    let joined = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let raw = if joined.starts_with('/') {
        joined.to_string()
    } else {
        format!("{}/{}", ws.to_string_lossy(), joined)
    };
    let target = canon(&raw);
    let read_only = matches!(name, "read_file" | "list_dir");
    let in_ws = target.as_deref().map(|t| t == ws || t.starts_with(ws)).unwrap_or(false);
    let in_skill = read_only
        && target
            .as_deref()
            .map(|t| skill_roots.iter().any(|r| t.starts_with(r)))
            .unwrap_or(false);
    let Some(target) = target.filter(|_| in_ws || in_skill) else {
        return ToolResult { ok: false, output: format!("outside workspace: {joined}") };
    };
    match name {
        "list_dir" => {
            let mut out = String::new();
            let mut n = 0;
            if let Ok(rd) = std::fs::read_dir(&target) {
                for entry in rd.flatten() {
                    n += 1;
                    if n > 200 {
                        out += "... (truncated)\n";
                        break;
                    }
                    let slash = if entry.path().is_dir() { "/" } else { "" };
                    out += &format!("{}{}\n", entry.file_name().to_string_lossy(), slash);
                }
            }
            ToolResult { ok: true, output: if out.is_empty() { "(empty)".into() } else { out } }
        }
        "read_file" => match std::fs::read_to_string(&target) {
            Ok(text) => {
                let mut out = String::new();
                for line in text.lines() {
                    if out.len() >= 64 * 1024 {
                        break;
                    }
                    out += line;
                    out.push('\n');
                }
                ToolResult { ok: true, output: if out.is_empty() { "(empty)".into() } else { out } }
            }
            Err(_) => ToolResult { ok: false, output: format!("cannot open: {joined}") },
        },
        "write_file" => {
            let content = args.get("content").and_then(Value::as_str).unwrap_or("");
            match std::fs::write(&target, content) {
                Ok(()) => ToolResult { ok: true, output: format!("wrote {joined}") },
                Err(e) => ToolResult { ok: false, output: e.to_string() },
            }
        }
        "bash" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            let spawned = tokio::process::Command::new("timeout")
                .args(["10", "/bin/bash", "-c", cmd])
                .current_dir(ws)
                .output()
                .await;
            let out = match spawned {
                Ok(o) => out_ok(o),
                Err(_) => match tokio::process::Command::new("/bin/bash").arg("-c").arg(cmd).current_dir(ws).output().await {
                    Ok(o) => out_ok(o),
                    Err(_) => (true, "(no output)".to_string()),
                },
            };
            ToolResult { ok: out.0, output: out.1 }
        }
        other => ToolResult { ok: false, output: format!("unknown tool: {other}") },
    }
}

/// The C++ harness treated bash output as success regardless of exit code.
fn out_ok(o: std::process::Output) -> (bool, String) {
    let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
    if text.len() > 64 * 1024 {
        text.truncate(64 * 1024);
    }
    (true, if text.is_empty() { "(no output)".into() } else { text })
}

pub async fn run(st: Arc<State>, body: Value) -> hyper::Response<crate::body::Chan> {
    let task = body.get("task").and_then(Value::as_str).unwrap_or("").to_string();
    // Image attachments ride with the task as base64 data URIs — same contract
    // as the seppia engine's /v1/agent. Without this the web UI's photos never
    // reach the model and the agent answers "I don't see any photo".
    let mut images: Vec<String> = Vec::new();
    if let Some(Value::Array(items)) = body.get("images") {
        for item in items {
            if let Some(uri) = item.as_str() {
                images.push(uri.to_string());
            }
        }
    }
    if task.is_empty() && images.is_empty() {
        return with_status(json!({"error": "task required"}), 400);
    }
    let ws = canon(&expand(body.get("workspace").and_then(Value::as_str).unwrap_or(".")));
    let Some(ws) = ws.filter(|p| p.is_dir()) else {
        return with_status(json!({"error": "workspace is not a directory"}), 400);
    };
    *st.workspace.lock().unwrap_or_else(|e| e.into_inner()) = Some(ws.clone());
    let max_turns = body.get("max_turns").and_then(Value::as_i64).unwrap_or(MAX_TURNS_DEFAULT).clamp(1, 64);
    let home = std::env::var("HOME").ok();
    let skills = skills::load_skills(&skills::default_dirs(&ws, home.as_deref().map(Path::new)), 24);
    let skill_roots: Vec<PathBuf> = skills.iter().filter_map(|s| s.file.parent().map(|p| p.to_path_buf())).collect();

    let ws_disp = ws.to_string_lossy();
    let mut sys = format!(
        "You are a local coding agent. Tools run on the machine hosting you; the workspace is {ws_disp}. Prefer tools over guessing; answer concisely."
    );
    if !skills.is_empty() {
        sys += "\n\nSkills — read the listed file before applying the skill:";
        for s in &skills {
            sys += &format!("\n- {}: {} ({})", s.name, s.description, s.file.display());
        }
    }

    // Prior turns the client carries (same contract as the seppia engine's
    // /v1/agent: {role: user|assistant, content}); without these the agent
    // wakes up amnesiac every run and the web UI's conversation memory dies.
    let mut messages = vec![json!({"role": "system", "content": sys})];
    if let Some(Value::Array(items)) = body.get("history") {
        let mut history: Vec<Value> = Vec::new();
        let mut chars = 0usize;
        for m in items {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            let content = m.get("content").and_then(Value::as_str).unwrap_or("");
            if (role != "user" && role != "assistant") || content.is_empty() {
                continue;
            }
            history.push(json!({"role": role, "content": content}));
            chars += content.len();
        }
        while chars > HISTORY_MAX_CHARS && history.len() > 1 {
            chars -= history[0]["content"].as_str().map(str::len).unwrap_or(0);
            history.remove(0);
        }
        messages.extend(history);
    }
    if images.is_empty() {
        messages.push(json!({"role": "user", "content": task}));
    } else {
        // Mirror the engine's agent: text part first, then one image_url part
        // per attached data URI; /v1/chat/completions decodes them upstream.
        let mut content = Vec::with_capacity(images.len() + 1);
        if !task.is_empty() {
            content.push(json!({"type": "text", "text": task}));
        }
        for uri in &images {
            content.push(json!({"type": "image_url", "image_url": {"url": uri}}));
        }
        messages.push(json!({"role": "user", "content": content}));
    }
    let (tx, rx) = mpsc::channel::<Bytes>(64);
    let st = st.clone();
    tokio::spawn(async move {
        macro_rules! emit {
            ($ev:expr, $data:expr) => {{
                let payload = serde_json::to_string(&$data).unwrap_or_else(|_| "{}".into());
                let _ = tx.send(Bytes::from(format!("event: {}\ndata: {}\n\n", $ev, payload))).await;
            }};
        }
        let started = Instant::now();
        let deadline = started + Duration::from_secs(TIMEOUT_S);
        let mut first_ms = -1.0f64;
        let mut usage_sum = json!({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0});
        let mut bytes_used = 0usize;
        let mut workspace = ws.clone();
        emit!("start", json!({"workspace": workspace.to_string_lossy(), "roots": [workspace.to_string_lossy()], "max_turns": max_turns, "bash": true, "tools": ["list_dir", "read_file", "write_file", "bash", "set_workspace", "browser", "ssh_exec"]}));
        let tools = tools_schema();
        let cfg = { st.cfg.lock().expect("cfg lock").clone() };
        let mut turn = 0i64;
        let status = loop {
            if Instant::now() >= deadline {
                break "timeout";
            }
            turn += 1;
            emit!("turn", json!({"turn": turn}));
            let mut up = json!({"messages": messages.clone(), "tools": tools, "stream": false});
            if !cfg.model.is_empty() {
                up["model"] = json!(cfg.model);
            }
            let base = match crate::upstream::resolve(&cfg.base).await {
                Some(b) => b,
                None => {
                    emit!("error", json!({"message": "no OpenAI-compatible backend found (upstream points at this server)"}));
                    break "error";
                }
            };
            let Some(reply) = chat_once(&base, &cfg.key, &up, &st.prompt_tokens).await else {
                emit!("error", json!({"message": format!("upstream chat failed ({})", base)}));
                break "error";
            };
            if let Some(u) = reply.get("usage").and_then(Value::as_object) {
                for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
                    let delta = u.get(key).and_then(Value::as_i64).unwrap_or(0);
                    usage_sum[key] = json!(usage_sum[key].as_i64().unwrap_or(0) + delta);
                }
            }
            if first_ms < 0.0 {
                first_ms = started.elapsed().as_secs_f64() * 1000.0;
            }
            let choices = reply.get("choices").and_then(Value::as_array).cloned().unwrap_or_default();
            if choices.is_empty() {
                emit!("error", json!({"message": "upstream returned no choices"}));
                break "error";
            }
            let msg = choices[0].get("message").cloned().unwrap_or(Value::Object(Default::default()));
            // Buffered upstream call: the thinking trace rides along in the
            // reply; surface it as a delta so the UI's thought trace fills.
            if let Some(reasoning) = msg.get("reasoning_content").and_then(Value::as_str) {
                if !reasoning.is_empty() {
                    emit!("delta", json!({"reasoning": reasoning}));
                }
            }
            let content = msg.get("content").and_then(Value::as_str).unwrap_or("").to_string();
            if !content.is_empty() {
                bytes_used += content.len();
                emit!("delta", json!({"content": content}));
                messages.push(json!({"role": "assistant", "content": content}));
            }
            let calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
            if calls.is_empty() {
                break "complete";
            }
            messages.push(json!({"role": "assistant", "content": content, "tool_calls": calls}));
            for call in calls {
                let id = call.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                let fnv = call.get("function").cloned().unwrap_or_default();
                let name = fnv.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                let arg_str = fnv.get("arguments").and_then(Value::as_str).unwrap_or("{}").to_string();
                let args: Value = serde_json::from_str(&arg_str).unwrap_or_else(|_| json!({}));
                emit!("tool_call", json!({"name": name, "arguments": arg_str}));
                let tr = if name == "browser" {
                    match crate::browser::run(&args).await {
                        Ok(out) => ToolResult { ok: true, output: out },
                        Err(e) => ToolResult { ok: false, output: format!("browser error: {e}") },
                    }
                } else if name == "ssh_exec" {
                    let host = args.get("host").and_then(Value::as_str).unwrap_or("").trim().to_string();
                    let command = args.get("command").and_then(Value::as_str).unwrap_or("");
                    if host.is_empty() || command.is_empty() {
                        ToolResult { ok: false, output: "ssh_exec needs host and command".into() }
                    } else {
                        match tokio::time::timeout(
                            std::time::Duration::from_secs(30),
                            tokio::process::Command::new("ssh")
                                .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=accept-new", &host, command])
                                .current_dir(&workspace)
                                .output(),
                        )
                        .await
                        {
                            Ok(Ok(o)) => {
                                let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                                let err = String::from_utf8_lossy(&o.stderr).into_owned();
                                if !err.trim().is_empty() {
                                    text.push_str(&err);
                                }
                                ToolResult { ok: o.status.success(), output: text.chars().take(4000).collect() }
                            }
                            Ok(Err(e)) => ToolResult { ok: false, output: format!("ssh spawn: {e}") },
                            Err(_) => ToolResult { ok: false, output: "ssh timed out (30s)".into() },
                        }
                    }
                } else {
                    run_tool(&name, &args, &workspace, &skill_roots).await
                };
                if name == "set_workspace" && tr.ok {
                    workspace = PathBuf::from(&tr.output);
                    *st.workspace.lock().unwrap_or_else(|e| e.into_inner()) = Some(workspace.clone());
                    emit!("workspace_changed", json!({"workspace": workspace.to_string_lossy()}));
                }
                let shown = if bytes_used > TOTAL_BYTES {
                    "[omitted: budget exhausted]".to_string()
                } else {
                    let mut shown = tr.output.clone();
                    if shown.len() > RESULT_BYTES {
                        shown.truncate(RESULT_BYTES);
                    }
                    shown
                };
                bytes_used += tr.output.len();
                emit!("tool_result", json!({"name": name, "ok": tr.ok, "output": shown}));
                messages.push(json!({"role": "tool", "tool_call_id": id, "content": if tr.ok { tr.output } else { format!("error: {}", tr.output) }}));
            }
        };
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        emit!("harness", json!({"first_byte_ms": first_ms, "total_ms": total_ms, "usage": usage_sum}));
        emit!("done", json!({"status": status, "turns": turn}));
    });
    crate::state::sse_res(rx)
}
