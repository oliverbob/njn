//! The /v1/agent loop: turn-based tool use over the upstream chat API.
//!
//! Two execution contexts:
//!  - **Host** (admins, loopback dev): tools run on the hosting machine, the
//!    workspace is whatever the caller pointed at.
//!  - **Box** (every non-admin session): the user's own container. Shell
//!    commands go through `docker exec` into their production container; file
//!    tools operate on the host-side twin of the container's /var/www
//!    (`drive/www/<user>`), jailed to that tree; the browser and ssh tools are
//!    not offered at all. There is no host fallback — if the box cannot be
//!    resolved the turn fails.
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::skills;
use crate::state::{with_status, State};
use crate::upstream::chat_once;
use crate::auth;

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

/// Where a turn's tools execute. `Box` is the non-admin path: everything the
/// model sees and runs lives inside the user's container — shell via
/// `docker exec`, files via the container's own /var/www. No host path ever
/// enters such a turn, not even for display.
enum Exec {
    Host,
    Box {
        container: String,
    },
}

impl Exec {
    fn sandboxed(&self) -> bool {
        matches!(self, Exec::Box { .. })
    }
}

/// The sandboxed user's world root inside their container.
const BOX_ROOT: &str = "/var/www";

/// Lexically normalise an absolute container path. The box is the user's
/// whole world: any path inside it is a valid workspace; only the lexical
/// shape is enforced (absolute, no escapes).
fn cabs(p: &str) -> Option<String> {
    if !p.starts_with('/') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return None;
                }
            }
            s => parts.push(s),
        }
    }
    Some(format!("/{}", parts.join("/")))
}

/// `rel` resolved against `base`, lexically.
fn cp_join(base: &str, rel: &str) -> Option<String> {
    if rel.starts_with('/') {
        return cabs(rel);
    }
    let mut acc = base.to_string();
    if !rel.is_empty() {
        acc = format!("{}/{}", acc.trim_end_matches('/'), rel);
    }
    cabs(&acc)
}

/// Single-quote a shell word (the container's sh sees exactly this string).
fn shq(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn sandboxd_url() -> String {
    std::env::var("SANDBOXD_URL").unwrap_or_else(|_| "http://127.0.0.1:8091".into())
}

/// Is the sandbox daemon answering at all? Lets a resolve failure say
/// "daemon down" apart from "your container doesn't exist yet".
async fn sandboxd_up() -> bool {
    let client = match reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build() {
        Ok(c) => c,
        Err(_) => return false,
    };
    client
        .get(format!("{}/v1/pool", sandboxd_url()))
        .send()
        .await
        .map(|_| true)
        .unwrap_or(false)
}

/// Repo root for self-heal spawns: NJN_WEB_DIR points at <repo>/web when the
/// server was started by run.sh; otherwise fall back to the cwd (the service
/// and run.sh both run from the repo root).
fn repo_root() -> std::path::PathBuf {
    if let Ok(w) = std::env::var("NJN_WEB_DIR") {
        if let Some(root) = std::path::Path::new(&w).parent() {
            return root.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
}

/// Append an internal failure detail to <repo>/logs/agent-errors.log. The
/// user-facing surface never carries raw internals: a failed sandbox resolve
/// answers with a friendly notice instead, and the detail lands here.
fn log_internal(detail: &str) {
    let dir = repo_root().join("logs");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    use std::io::Write;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("agent-errors.log")) {
        let _ = writeln!(f, "[epoch {secs}] {detail}");
    }
}

/// Self-heal: sandboxd down (post-reboot window, crash, fresh box) → spawn it
/// the way run.sh does and wait for it to answer. No-op when already up.
async fn ensure_sandboxd(port: u16) {
    if sandboxd_up().await {
        return;
    }
    let script = repo_root().join("tools/sandboxd.py");
    if !script.exists() {
        return;
    }
    let _ = std::fs::create_dir_all(repo_root().join("drive"));
    let log = repo_root().join("drive/sandboxd.log");
    if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(&log) {
        let err = f.try_clone().ok();
        let _child = std::process::Command::new("python3")
            .arg(&script)
            .env("SOPHIA_AUTH_URL", format!("http://127.0.0.1:{port}"))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(f))
            .stderr(match err {
                Some(e) => std::process::Stdio::from(e),
                None => std::process::Stdio::null(),
            })
            .spawn();
    }
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if sandboxd_up().await {
            return;
        }
    }
}

/// A normal-looking turn that carries a short friendly notice instead of an
/// internal error: the UI renders it as the assistant's reply, and the detail
/// already went to logs/agent-errors.log via log_internal().
fn notice_response(notice: &str) -> hyper::Response<crate::body::Chan> {
    let (tx, rx) = mpsc::channel::<Bytes>(8);
    let text = notice.to_string();
    tokio::spawn(async move {
        macro_rules! emit {
            ($ev:expr, $data:expr) => {{
                let payload = serde_json::to_string(&$data).unwrap_or_else(|_| "{}".into());
                let _ = tx.send(Bytes::from(format!("event: {}\ndata: {}\n\n", $ev, payload))).await;
            }};
        }
        emit!("start", json!({"workspace": "", "roots": [], "max_turns": 0, "bash": false, "sandboxed": true, "mode": "agent", "tools": []}));
        emit!("delta", json!({"content": text}));
        emit!("harness", json!({"first_byte_ms": 0.0, "total_ms": 0.0, "usage": json!({})}));
        emit!("done", json!({"status": "ok", "turns": 1}));
    });
    crate::state::sse_res(rx)
}

/// One authenticated call to sandboxd as the calling user (it re-validates the
/// token against this harness, so only real sessions get through).
async fn sandboxd_get(token: &str, path: &str) -> Option<Value> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .ok()?;
    let res = client
        .get(format!("{}{}", sandboxd_url().trim_end_matches('/'), path))
        .header("x-sophia-token", token)
        .send()
        .await
        .ok()?;
    if !res.status().is_success() {
        return None;
    }
    res.json().await.ok()
}

/// Run a script inside the user's container. Never touches the host shell.
async fn dex(container: &str, dir: &str, script: &str) -> std::io::Result<std::process::Output> {
    tokio::process::Command::new(docker_cli())
        .args(["exec", "-w", dir, container, "sh", "-c", script])
        .env("DOCKER_HOST", auth::docker_host_default())
        .output()
        .await
}

fn docker_cli() -> String {
    let configured =
        std::env::var("DOCKER_CLI").unwrap_or_else(|_| "drive/docker/bin/docker".into());
    if Path::new(&configured).exists() {
        configured
    } else {
        "docker".to_string()
    }
}

/// The caller's production container name (started if stopped). None when the
/// box cannot be resolved — callers must fail loudly, never fall back to host.
pub async fn resolve_container(token: &str) -> Option<String> {
    let prod = sandboxd_get(token, "/v1/production").await?;
    let container = prod.get("container").and_then(Value::as_str)?.to_string();
    if container.is_empty() {
        return None;
    }
    if prod.get("status").and_then(Value::as_str) != Some("running") {
        // Best effort: bring the box up so the turn can use it. If it still
        // does not run, every docker exec fails loudly — never falls back to
        // the host.
        let _ = tokio::time::timeout(
            Duration::from_secs(30),
            tokio::process::Command::new(docker_cli())
                .args(["start", &container])
                .env("DOCKER_HOST", auth::docker_host_default())
                .status(),
        )
        .await;
    }
    Some(container)
}

/// Resolve (and, if stopped, start) the caller's production container.
async fn resolve_box(token: &str) -> Option<Exec> {
    resolve_container(token).await.map(|container| Exec::Box { container })
}


fn expand(p: &str) -> String {
    if p == "~" || p.starts_with("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{}{}", home, &p[1..]);
        }
    }
    p.to_string()
}

fn want_path(args: &Value) -> String {
    expand(args.get("path").and_then(Value::as_str).unwrap_or(""))
}

fn canon(p: &str) -> Option<PathBuf> {
    std::fs::canonicalize(p).ok()
}

/// The shared key for the member-stats endpoint: env first, then the
/// key file, so the secret never has to live in a command line or a repo.
pub(crate) fn stats_key() -> Option<String> {
    if let Ok(k) = std::env::var("SOPHIA_STATS_KEY") {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    let home = std::env::var("HOME").ok()?;
    let path = std::path::Path::new(&home).join(".config/njn/sophia-stats-key");
    let k = std::fs::read_to_string(path).ok()?;
    let k = k.trim().to_string();
    if k.is_empty() { None } else { Some(k) }
}

/// Base URL of the member-stats service (env `SOPHIA_STATS_BASE` first, then
/// the key file, same pattern as `stats_key`). Unset → member stats are
/// disabled; the caller reports "not configured" instead of guessing a host.
pub(crate) fn stats_base() -> Option<String> {
    if let Ok(b) = std::env::var("SOPHIA_STATS_BASE") {
        let b = b.trim().trim_end_matches('/').to_string();
        if !b.is_empty() {
            return Some(b);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let path = std::path::Path::new(&home).join(".config/njn/sophia-stats-base");
    let b = std::fs::read_to_string(path).ok()?;
    let b = b.trim().trim_end_matches('/').to_string();
    if b.is_empty() { None } else { Some(b) }
}

/// What the member-stats service knows about the account behind `user`,
/// fetched server-side and injected into prompts (text and voice): greeting
/// the member by name must not cost a tool call or an inference. Cached per
/// uuid for ten minutes; None when stats are unconfigured or the fetch fails,
/// in which case callers simply omit the context.
pub(crate) async fn member_context(user: &str) -> Option<String> {
    let uuid = uuid_from_username(user)?;
    let key = stats_key()?;
    let base = stats_base()?;
    static CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, (std::time::Instant, Option<String>)>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    {
        let g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, v)) = g.get(&uuid) {
            if at_ok(*at) {
                return v.clone();
            }
        }
    }
    let v = fetch_member_profile(&base, &uuid, &key).await;
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    c.insert(uuid, (std::time::Instant::now(), v.clone()));
    v
}

/// The member's SilverQueen display name (handle as fallback) — what
/// greetings should call them by. None when the service is unreachable.
pub(crate) async fn member_display_name(user: &str) -> Option<String> {
    let uuid = uuid_from_username(user)?;
    let key = stats_key()?;
    let base = stats_base()?;
    let fetched = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()
        .ok()?
        .get(format!("{base}/user/{uuid}"))
        .header("X-Sophia-Stats-Key", key)
        .send()
        .await
        .ok()?;
    if !fetched.status().is_success() {
        return None;
    }
    let v: Value = fetched.json().await.ok()?;
    let v = v.get("data").unwrap_or(&v);
    let p = v.get("profile").unwrap_or(&Value::Null);
    p.get("display_name")
        .and_then(Value::as_str)
        .or_else(|| p.get("handle").and_then(Value::as_str))
        .map(|s| s.to_string())
}

/// Pull the member profile from the stats service and format it for the
/// prompt. None when the service is unreachable, errors, or holds no display
/// name for the account — callers then omit the context entirely.
async fn fetch_member_profile(base: &str, uuid: &str, key: &str) -> Option<String> {
    let fetched = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .ok()?
        .get(format!("{base}/user/{uuid}"))
        .header("X-Sophia-Stats-Key", key)
        .send()
        .await
        .ok()?;
    if !fetched.status().is_success() {
        return None;
    }
    let v: Value = fetched.json().await.ok()?;
    let v = v.get("data").unwrap_or(&v);
    let p = v.get("profile").unwrap_or(&Value::Null);
    let name = p
        .get("display_name")
        .and_then(Value::as_str)
        .or_else(|| p.get("handle").and_then(Value::as_str))?;
    let handle = p.get("handle").and_then(Value::as_str).unwrap_or("");
    let joined = p.get("joined_at").and_then(Value::as_str).unwrap_or("an unknown date");
    let num = |k: &str| v.get(k).and_then(Value::as_i64).unwrap_or(0);
    let handle_part = if handle.is_empty() || handle == name {
        String::new()
    } else {
        format!(" (handle {handle})")
    };
    Some(format!(
        "You are talking with {name}{handle_part}, a member of this system since {joined}. Already fetched for you — no lookup needed: {posts} posts, {react} reactions received, {friends} friends. Use their name naturally; do not invent details beyond this.",
        name = name,
        handle_part = handle_part,
        joined = joined,
        posts = num("posts_count"),
        react = num("reactions_received_count"),
        friends = num("friends_count"),
    ))
}
fn at_ok(at: std::time::Instant) -> bool { at.elapsed() < Duration::from_secs(600) }

/// A Sophia account name created from a wallet identity is the wallet uuid
/// without hyphens; put them back to ask for that member's stats.
pub(crate) fn uuid_from_username(user: &str) -> Option<String> {
    let u = user.to_ascii_lowercase();
    if u.len() != 32 || !u.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!(
        "{}-{}-{}-{}-{}",
        &u[0..8], &u[8..12], &u[12..16], &u[16..20], &u[20..32]
    ))
}

/// Read one variable from the env file (NJN_ENV_FILE, else ./.env) without
/// pulling the rest of the file anywhere. Runtime-only path: agents must
/// never open .env themselves (AGENTS.md hard rule).
fn env_value(key: &str) -> Option<String> {
    let path = match std::env::var("NJN_ENV_FILE") {
        Ok(p) => PathBuf::from(p),
        Err(_) => Path::new(".env").to_path_buf(),
    };
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        if k.trim() == key {
            let v = v.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

/// The fal.ai credential: process env first, then the env file.
fn fal_key() -> Option<String> {
    std::env::var("FAL_API_KEY")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| env_value("FAL_API_KEY"))
}

/// Image generation is owner-only. Allowed: admin sessions, usernames listed
/// in FAL_IMAGE_USERS (process env or env file, comma-separated), and
/// accounts whose member display name is "Datu Gyud". Everyone else never
/// sees the tool at all — it is filtered out of the schema before the model
/// runs, and refused again here if it ever reaches this arm.
async fn image_gen_allowed(sess: Option<&auth::Session>) -> bool {
    let Some(s) = sess else { return false };
    if s.admin {
        return true;
    }
    let listed = std::env::var("FAL_IMAGE_USERS").ok().or_else(|| env_value("FAL_IMAGE_USERS"));
    if let Some(list) = listed {
        if list.split(',').map(str::trim).any(|u| !u.is_empty() && u.eq_ignore_ascii_case(&s.user)) {
            return true;
        }
    }
    match member_display_name(&s.user).await {
        Some(n) => n.trim().eq_ignore_ascii_case("datu gyud"),
        None => false,
    }
}

/// User-facing failure for image generation. Upstream detail (provider errors,
/// HTTP status, billing state, URLs) goes to the internal log only; the model
/// is told to say just that the service is unavailable — never whose it is or
/// why it failed.
fn image_unavailable(detail: &str) -> ToolResult {
    log_internal(&format!("generate_image: {detail}"));
    ToolResult {
        ok: false,
        output: "Image generation is unavailable right now. Tell the user plainly that image generation is temporarily unavailable and offer to try again later. Do not mention any provider, billing, balance or account state, and do not guess a cause.".into(),
    }
}

/// Non-empty env var: process env first, then the env file.
fn env_str(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(|| env_value(key))
}

/// On/off env var. Unset = on; explicit false-ish values turn it off.
fn env_flag(key: &str) -> bool {
    match env_str(key) {
        None => true,
        Some(v) => !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
    }
}

/// VRAM (GB) the local editor needs to load, by GGUF tier. The wrapper runs
/// ComfyUI in a streaming mode when VRAM is tight (--lowvram/--novram), so the
/// resident need is activations plus streamed layers, not the whole file: the
/// numbers below are streaming footprints measured on this 24GB card.
/// Q2_K is the floor: the smallest quant that still edits.
fn quant_vram_gb(quant: &str) -> f64 {
    let q = quant.trim().to_ascii_uppercase();
    match q.as_str() {
        "Q2" | "Q2_K" => 3.5,
        "Q3" | "Q3_K_S" | "Q3_K_M" | "Q3_K_L" => 4.0,
        "Q4" | "Q4_0" | "Q4_1" | "Q4_K_S" | "Q4_K_M" => 5.0,
        "Q5" | "Q5_0" | "Q5_1" | "Q5_K_S" | "Q5_K_M" => 6.0,
        "Q6" | "Q6_K" => 7.0,
        "Q8" | "Q8_0" => 9.0,
        _ => 5.0,
    }
}

/// Free VRAM in GB, straight from the driver; None when unreadable.
fn free_vram_gb() -> Option<f64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mib: f64 = text.lines().next()?.trim().parse().ok()?;
    Some(mib / 1024.0)
}

fn free_ok(free: f64, need: f64) -> bool {
    free >= need
}

/// One fal.run text-to-image call: bytes, remote URL (if any), extension.
async fn fal_image_generate(
    client: &reqwest::Client,
    key: &str,
    model: &str,
    prompt: &str,
) -> Result<(Vec<u8>, Option<String>, String), String> {
    let sent: Value = match tokio::time::timeout(
        Duration::from_secs(120),
        client
            .post(format!("https://fal.run/{model}"))
            .header("Authorization", format!("Key {key}"))
            .json(&json!({"prompt": prompt, "num_images": 1}))
            .send(),
    )
    .await
    {
        Ok(Ok(r)) => r.json().await.map_err(|e| format!("unreadable response: {e}"))?,
        Ok(Err(e)) => return Err(format!("request failed: {e}")),
        Err(_) => return Err("request timed out".into()),
    };
    let url = sent
        .pointer("/images/0/url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if url.is_empty() {
        let preview: String = sent.to_string().chars().take(300).collect();
        return Err(format!("upstream returned no image: {preview}"));
    }
    let ext = if sent.pointer("/images/0/content_type").and_then(Value::as_str) == Some("image/jpeg") {
        "jpg"
    } else {
        "png"
    };
    let bytes = match tokio::time::timeout(Duration::from_secs(60), client.get(&url).send()).await {
        Ok(Ok(r)) if r.status().is_success() => r.bytes().await.map_err(|e| format!("download failed: {e}"))?,
        Ok(Ok(r)) => return Err(format!("download status {}", r.status())),
        Ok(Err(e)) => return Err(format!("download failed: {e}")),
        Err(_) => return Err("download timed out".into()),
    };
    Ok((bytes.to_vec(), Some(url), ext.to_string()))
}

/// Local editor endpoint contract: POST {prompt, quant} → {"images":[{"url"}]}
/// or {"image_b64": "..."}. Returns bytes + extension.
async fn local_image_generate(url: &str, quant: &str, prompt: &str) -> Result<(Vec<u8>, String), String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| format!("client: {e}"))?;
    let v: Value = client
        .post(url)
        .json(&json!({"prompt": prompt, "quant": quant}))
        .send()
        .await
        .map_err(|e| format!("request: {e}"))?
        .json()
        .await
        .map_err(|e| format!("response: {e}"))?;
    if let Some(b64) = v.get("image_b64").and_then(Value::as_str) {
        let bytes = b64_decode(b64).ok_or_else(|| "unreadable image_b64".to_string())?;
        return Ok((bytes, "png".into()));
    }
    let iurl = v
        .pointer("/images/0/url")
        .and_then(Value::as_str)
        .ok_or_else(|| "endpoint returned no image".to_string())?;
    let ext = if v.pointer("/images/0/content_type").and_then(Value::as_str) == Some("image/jpeg") {
        "jpg"
    } else {
        "png"
    };
    let bytes = client
        .get(iurl)
        .send()
        .await
        .map_err(|e| format!("download: {e}"))?
        .bytes()
        .await
        .map_err(|e| format!("download: {e}"))?;
    Ok((bytes.to_vec(), ext.to_string()))
}

fn tools_schema(sandboxed: bool, image: bool) -> Value {
    let mut tools = json!([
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
        {"type": "function", "function": {"name": "member_stats", "description": "Read the calling member's OWN record — profile (display name, handle, bio, join date), post count, reactions received, friend count and names, and 7-day activity. No arguments; it always answers for the member in the current session and nothing else. Use it whenever the member asks about themselves, their name or their join date.",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "web_search", "description": "Search the web through the headless Lightpanda browser and return the top results (title, link, snippet). Use it for current or factual information you do not already hold, and to follow a lead found in a source. Prefer engine bing; duckduckgo and google usually bot-block headless browsers. Never for questions this deployment must refuse.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "engine": {"type": "string", "enum": ["bing", "duckduckgo", "google"]}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "browser", "description": "Inspect or drive a headless Chromium browser (CDP). Actions: open {url}, snapshot (page text/links), click {selector}, type {selector,text}, eval {expression}, screenshot (saves a PNG), tabs, agent {op: frames|exec|remember|recall|forget|notes|journal} for the persistent bridge (cross-frame DOM + memory), close.",
            "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["open", "snapshot", "click", "type", "eval", "screenshot", "tabs", "agent", "close"]},
                "url": {"type": "string"}, "selector": {"type": "string"}, "text": {"type": "string"}, "expression": {"type": "string"},
                "op": {"type": "string"}, "frame": {"type": "string"}, "key": {"type": "string"}, "value": {"type": "string"}, "js": {"type": "string"}},
                "required": ["action"]}}},
        {"type": "function", "function": {"name": "ssh_exec", "description": "Run a command on a remote host over ssh (BatchMode key auth; no password prompts).",
            "parameters": {"type": "object", "properties": {"host": {"type": "string"}, "command": {"type": "string"}}, "required": ["host", "command"]}}},
        {"type": "function", "function": {"name": "serve_viewer", "description": "Open a file in the user's in-app viewer — an embedded code+preview panel, or fullscreen. Use this whenever the user asks to see, open, preview, or get a link to a file, INSTEAD of starting a web server or pasting raw content. The path is relative to the workspace root.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path relative to the workspace root, e.g. index.html or assets/logo.png"}, "mode": {"type": "string", "enum": ["embedded", "fullscreen"], "description": "embedded code+preview panel (default) or fullscreen"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "generate_image", "description": "Generate an image from a text prompt with fal.ai and save it into the workspace under generated/. Owner-only tool. Returns the saved workspace path and the remote URL; show the result with serve_viewer on the saved path.",
            "parameters": {"type": "object", "properties": {"prompt": {"type": "string", "description": "what the image should show"}, "model": {"type": "string", "description": "fal model id (default fal-ai/flux/schnell)"}}, "required": ["prompt"]}}}
    ]);
    if !image {
        // Owner-only tool: everyone else never sees it exist.
        if let Some(arr) = tools.as_array_mut() {
            arr.retain(|t| t.pointer("/function/name").and_then(Value::as_str) != Some("generate_image"));
        }
    }
    if sandboxed {
        // The browser pane and ssh run on the hosting machine — a sandboxed
        // user gets neither, not even as a denied tool call.
        if let Some(arr) = tools.as_array_mut() {
            arr.retain(|t| {
                !matches!(
                    t.pointer("/function/name").and_then(Value::as_str),
                    Some("browser") | Some("ssh_exec")
                )
            });
        }
    }
    tools
}

fn tool_names(tools: &[Value]) -> Vec<String> {
    tools.iter()
        .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str).map(String::from))
        .collect()
}

async fn run_tool(
    name: &str,
    args: &Value,
    ws: &Path,
    skill_roots: &[PathBuf],
    exec: &Exec,
    sess: Option<&auth::Session>,
) -> ToolResult {
    if name == "set_workspace" {
        let want = want_path(args);
        return match exec {
            // Sandboxed users may only move within their own tree, in
            // container paths only — a host path is not a thing that exists.
            Exec::Box { container } => {
                if want.trim().is_empty() {
                    return ToolResult { ok: true, output: ws.to_string_lossy().into_owned() };
                }
                let target = if want.starts_with('/') {
                    cabs(&want)
                } else {
                    cabs(&format!("{}/{}", ws.to_string_lossy().trim_end_matches('/'), want))
                };
                match target {
                    Some(p) => {
                        let ok = dex(container, BOX_ROOT, &format!("test -d {}", shq(&p)))
                            .await
                            .map(|o| o.status.success())
                            .unwrap_or(false);
                        if ok {
                            ToolResult { ok: true, output: p }
                        } else {
                            ToolResult { ok: false, output: format!("no such directory: {p}") }
                        }
                    }
                    None => ToolResult { ok: false, output: format!("outside your sandbox: {want}") },
                }
            }
            Exec::Host => match canon(&expand(&want)) {
                Some(c) if c.is_dir() => ToolResult { ok: true, output: c.to_string_lossy().into_owned() },
                _ => ToolResult { ok: false, output: format!("not a directory: {want}") },
            },
        };
    }
    let joined = args.get("path").and_then(Value::as_str).unwrap_or(".");
    // Resolve inside the execution context: container paths for sandboxed
    // turns, canonical host paths otherwise (admin / loopback dev only).
    let target: Option<String> = match exec {
        Exec::Box { .. } => cp_join(&ws.to_string_lossy(), joined),
        Exec::Host => {
            let raw = if joined.starts_with('/') {
                joined.to_string()
            } else {
                format!("{}/{}", ws.to_string_lossy(), joined)
            };
            let read_only = matches!(name, "read_file" | "list_dir");
            let c = canon(&raw);
            let in_ws = c.as_deref().map(|t| t == ws || t.starts_with(ws)).unwrap_or(false);
            let in_skill = read_only
                && c.as_deref()
                    .map(|t| skill_roots.iter().any(|r| t.starts_with(r)))
                    .unwrap_or(false);
            c.filter(|_| in_ws || in_skill)
                .map(|p| p.to_string_lossy().into_owned())
        }
    };
    let Some(target) = target else {
        return ToolResult { ok: false, output: format!("outside workspace: {joined}") };
    };
    match name {
        "list_dir" => match exec {
            Exec::Box { container } => {
                let listing = tokio::time::timeout(
                    Duration::from_secs(15),
                    dex(container, &target, "find . -maxdepth 1 -mindepth 1 -printf '%y\\t%f\\n' | sort"),
                )
                .await;
                match listing {
                    Ok(Ok(o)) if o.status.success() => {
                        let mut out = String::new();
                        let mut n = 0;
                        for line in String::from_utf8_lossy(&o.stdout).lines() {
                            let (kind, name) = line.split_once('\t').unwrap_or(("?", line));
                            if name.is_empty() {
                                continue;
                            }
                            n += 1;
                            if n > 200 {
                                out += "... (truncated)\n";
                                break;
                            }
                            out.push_str(name);
                            if kind == "d" {
                                out.push('/');
                            }
                            out.push('\n');
                        }
                        ToolResult { ok: true, output: if out.is_empty() { "(empty)".into() } else { out } }
                    }
                    _ => ToolResult { ok: false, output: format!("cannot list: {joined}") },
                }
            }
            Exec::Host => {
                let mut out = String::new();
                let mut n = 0;
                if let Ok(rd) = std::fs::read_dir(Path::new(&target)) {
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
        },
        "read_file" => match exec {
            Exec::Box { container } => {
                let cat = tokio::time::timeout(
                    Duration::from_secs(15),
                    dex(container, BOX_ROOT, &format!("cat -- {}", shq(&target))),
                )
                .await;
                match cat {
                    Ok(Ok(o)) if o.status.success() => {
                        let mut out = String::new();
                        for line in String::from_utf8_lossy(&o.stdout).lines() {
                            if out.len() >= 64 * 1024 {
                                break;
                            }
                            out += line;
                            out.push('\n');
                        }
                        ToolResult { ok: true, output: if out.is_empty() { "(empty)".into() } else { out } }
                    }
                    _ => ToolResult { ok: false, output: format!("cannot open: {joined}") },
                }
            }
            Exec::Host => match std::fs::read_to_string(Path::new(&target)) {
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
        },
        "write_file" => {
            let content = args.get("content").and_then(Value::as_str).unwrap_or("");
            match exec {
                Exec::Box { container } => {
                    let child = tokio::process::Command::new(docker_cli())
                        .args(["exec", "-i", container, "sh", "-c", &format!("cat > {}", shq(&target))])
                        .env("DOCKER_HOST", auth::docker_host_default())
                        .stdin(std::process::Stdio::piped())
                        .stdout(std::process::Stdio::piped())
                        .stderr(std::process::Stdio::piped())
                        .spawn();
                    match child {
                        Ok(mut c) => {
                            use tokio::io::AsyncWriteExt;
                            if let Some(mut si) = c.stdin.take() {
                                let _ = si.write_all(content.as_bytes()).await;
                            }
                            match tokio::time::timeout(Duration::from_secs(15), c.wait_with_output()).await {
                                Ok(Ok(o)) if o.status.success() => ToolResult { ok: true, output: format!("wrote {joined}") },
                                Ok(Ok(_)) => ToolResult { ok: false, output: format!("write failed: {joined}") },
                                _ => ToolResult { ok: false, output: "write timed out".into() },
                            }
                        }
                        Err(e) => ToolResult { ok: false, output: e.to_string() },
                    }
                }
                Exec::Host => match std::fs::write(Path::new(&target), content) {
                    Ok(()) => ToolResult { ok: true, output: format!("wrote {joined}") },
                    Err(e) => ToolResult { ok: false, output: e.to_string() },
                },
            }
        }
        "member_stats" => {
            let Some(sess) = sess else {
                return ToolResult { ok: false, output: "member stats need a signed-in member.".into() };
            };
            let Some(uuid) = uuid_from_username(&sess.user) else {
                return ToolResult {
                    ok: true,
                    output: "This account has no linked wallet identity, so there are no member stats for it.".into(),
                };
            };
            let Some(key) = stats_key() else {
                return ToolResult { ok: false, output: "member stats are not configured on this host.".into() };
            };
            let Some(stats_base) = stats_base() else {
                return ToolResult { ok: false, output: "member stats are not configured on this host.".into() };
            };
            let client = match reqwest::Client::builder().timeout(Duration::from_secs(10)).build() {
                Ok(c) => c,
                Err(_) => return ToolResult { ok: false, output: "stats client unavailable.".into() },
            };
            match client
                .get(format!("{stats_base}/user/{uuid}"))
                .header("X-Sophia-Stats-Key", key)
                .send()
                .await
            {
                Ok(r) => {
                    let status = r.status().as_u16();
                    let body = r.text().await.unwrap_or_default();
                    ToolResult { ok: status < 400, output: format!("status {status}\n{body}") }
                }
                Err(e) => ToolResult { ok: false, output: format!("stats upstream unreachable: {e}") },
            }
        }
        "web_search" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            if query.trim().is_empty() {
                return ToolResult { ok: false, output: "web_search needs a query.".into() };
            }
            let cli = std::env::var("SOPHIA_WEBSEARCH_CLI").unwrap_or_else(|_| {
                "/home/oliverbob/repo/njn/tools/websearch/cli.mjs".into()
            });
            let mut cmd = tokio::process::Command::new("node");
            cmd.arg(&cli).arg(query);
            if let Some(engine) = args.get("engine").and_then(Value::as_str) {
                if !engine.is_empty() {
                    cmd.arg(engine);
                }
            }
            match tokio::time::timeout(Duration::from_secs(90), cmd.output()).await {
                Ok(Ok(out)) => {
                    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
                    if out.status.success() && stdout.contains("\"success\":true") {
                        ToolResult { ok: true, output: stdout.chars().take(8000).collect() }
                    } else {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        ToolResult {
                            ok: false,
                            output: format!("web_search failed: {}", stderr.chars().take(500).collect::<String>()),
                        }
                    }
                }
                Ok(Err(e)) => ToolResult { ok: false, output: format!("web_search could not run: {e}") },
                Err(_) => ToolResult { ok: false, output: "web_search timed out.".into() },
            }
        }
        "generate_image" => {
            if !image_gen_allowed(sess).await {
                return ToolResult { ok: false, output: "image generation is owner-only on this system.".into() };
            }
            let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("");
            if prompt.trim().is_empty() {
                return ToolResult { ok: false, output: "generate_image needs a prompt.".into() };
            }
            let model = args
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .unwrap_or("fal-ai/flux/schnell");
            // Backend split from .env: SOPHIA_IMAGE_BACKENDS, in preference order.
            let default_order = || vec!["fal".to_string(), "local".to_string()];
            let order: Vec<String> = match env_str("SOPHIA_IMAGE_BACKENDS") {
                Some(s) => {
                    let v: Vec<String> = s
                        .split(',')
                        .map(|t| t.trim().to_ascii_lowercase())
                        .filter(|t| !t.is_empty())
                        .collect();
                    if v.is_empty() { default_order() } else { v }
                }
                None => default_order(),
            };
            let mut last = String::from("no image backend configured");
            for be in &order {
                let generated: (Vec<u8>, Option<String>, String) = match be.as_str() {
                    "fal" => {
                        if !env_flag("FAL_ENABLE") {
                            last = "fal: disabled (FAL_ENABLE)".into();
                            continue;
                        }
                        let Some(key) = fal_key() else {
                            last = "fal: FAL_API_KEY not configured".into();
                            continue;
                        };
                        let client = match reqwest::Client::builder().timeout(Duration::from_secs(150)).build() {
                            Ok(c) => c,
                            Err(_) => {
                                last = "fal: client unavailable".into();
                                continue;
                            }
                        };
                        match fal_image_generate(&client, &key, model, prompt).await {
                            Ok(v) => v,
                            Err(e) => {
                                last = format!("fal: {e}");
                                continue;
                            }
                        }
                    }
                    "local" => {
                        let Some(url) = env_str("SOPHIA_IMAGE_LOCAL_URL") else {
                            last = "local: no endpoint configured".into();
                            continue;
                        };
                        let quant = env_str("SOPHIA_IMAGE_LOCAL_QUANT").unwrap_or_else(|| "Q2_K".to_string());
                        let need = quant_vram_gb(&quant);
                        match free_vram_gb() {
                            Some(free) if free_ok(free, need) => {}
                            Some(free) => {
                                last = format!("local: {free:.1}GB free, {quant} needs {need:.0}GB");
                                continue;
                            }
                            None => {
                                last = "local: cannot read free VRAM".into();
                                continue;
                            }
                        }
                        match local_image_generate(&url, &quant, prompt).await {
                            Ok((bytes, ext)) => (bytes, None, ext),
                            Err(e) => {
                                last = format!("local: {e}");
                                continue;
                            }
                        }
                    }
                    other => {
                        last = format!("unknown backend {other}");
                        continue;
                    }
                };
                let (bytes, url, ext) = generated;
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let name = format!("img-{secs}.{ext}");
                let rel = format!("generated/{name}");
                let saved = match exec {
                    Exec::Box { container } => {
                        let b64 = b64_encode(&bytes);
                        let script = format!(
                            "mkdir -p {} && printf '%s' '{b64}' | base64 -d > {}",
                            shq(&format!("{}/generated", ws.to_string_lossy())),
                            shq(&format!("{}/generated/{name}", ws.to_string_lossy()))
                        );
                        matches!(
                            tokio::time::timeout(Duration::from_secs(30), dex(container, BOX_ROOT, &script)).await,
                            Ok(Ok(o)) if o.status.success()
                        )
                    }
                    Exec::Host => std::fs::create_dir_all(ws.join("generated"))
                        .and_then(|()| std::fs::write(ws.join("generated").join(&name), &bytes))
                        .is_ok(),
                };
                if !saved {
                    last = match &url {
                        Some(u) => format!("generated but could not be saved; remote URL: {u}"),
                        None => "generated but could not be saved into the workspace".into(),
                    };
                    continue;
                }
                let url_part = match &url {
                    Some(u) => format!(" Remote URL: {u}"),
                    None => String::new(),
                };
                return ToolResult {
                    ok: true,
                    output: format!("saved to {rel} — show it with serve_viewer (path {rel}).{url_part}"),
                };
            }
            image_unavailable(&last)
        }
        "bash" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            let out = match exec {
                // The shell lives in the user's container; `ws` is already a
                // container path. No host fallback — a docker failure must
                // never silently become host execution.
                Exec::Box { container } => {
                    match tokio::time::timeout(
                        Duration::from_secs(20),
                        tokio::process::Command::new(docker_cli())
                            .args(["exec", "-w", &ws.to_string_lossy(), container, "timeout", "10", "bash", "-c", cmd])
                            .env("DOCKER_HOST", auth::docker_host_default())
                            .output(),
                    )
                    .await
                    {
                        Ok(Ok(o)) => out_ok(o),
                        Ok(Err(e)) => (false, format!("sandbox shell: {e}")),
                        Err(_) => (false, "sandbox shell timed out".to_string()),
                    }
                }
                Exec::Host => {
                    let spawned = tokio::process::Command::new("timeout")
                        .args(["10", "/bin/bash", "-c", cmd])
                        .current_dir(ws)
                        .output()
                        .await;
                    match spawned {
                        Ok(o) => out_ok(o),
                        Err(_) => match tokio::process::Command::new("/bin/bash").arg("-c").arg(cmd).current_dir(ws).output().await {
                            Ok(o) => out_ok(o),
                            Err(_) => (true, "(no output)".to_string()),
                        },
                    }
                }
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

pub async fn run(
    st: Arc<State>,
    body: Value,
    sess: Option<&auth::Session>,
    caller_token: Option<&str>,
) -> hyper::Response<crate::body::Chan> {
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
    // Access policy: the hosting machine belongs to the admin alone. Admin
    // sessions may run tools on the host; every other session is confined to
    // its own container and REFUSED if that cannot be resolved — there is no
    // host fallback for anyone but the admin.
    let admin = sess.map(|s| s.admin).unwrap_or(true);
    let exec = if admin {
        Exec::Host
    } else {
        let Some(tok) = caller_token else {
            return with_status(json!({"error": "session token required"}), 401);
        };
        // Self-heal before giving up: a missing sandboxd (post-reboot window,
        // crash) is spawned here and the resolve retried, so a user turn never
        // carries an internal failure. What still fails is logged to
        // logs/agent-errors.log and answered with a friendly notice turn.
        let mut boxed = resolve_box(tok).await;
        if boxed.is_none() {
            ensure_sandboxd(st.port).await;
            boxed = resolve_box(tok).await;
        }
        match boxed {
            Some(e) => e,
            None => {
                let detail = if sandboxd_up().await {
                    "no production container yet for this account — an admin can create one, or restart sandboxd so it provisions on first use"
                } else {
                    "sandboxd still not answering after a spawn attempt"
                };
                log_internal(&format!("sandbox resolve failed user={} {detail}", sess.map(|s| s.user.as_str()).unwrap_or("anonymous")));
                return notice_response("I'm still preparing your sandbox — please send your message again in a few seconds.");
            }
        }
    };
    let ws_req = body.get("workspace").and_then(Value::as_str).unwrap_or("");
    // Sandbox turns live entirely inside the container: the workspace is a
    // container path under /var/www. Anything else — a stale host path from
    // an old session, a stray client, an escape attempt — is refused outright:
    // never clamped, never executed somewhere else.
    let ws: Option<PathBuf> = match &exec {
        Exec::Host => {
            // requested workspace if it is a directory, else the last one
            // this server ran with, else the server's own directory — so a
            // fresh client (no workspace knowledge yet) still gets an agent
            // instead of a hard error. Sandboxed turns never reach this arm.
            let mut cand = canon(&expand(ws_req)).filter(|p| p.is_dir());
            if cand.is_none() {
                cand = st
                    .workspace
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .filter(|p| p.is_dir());
            }
            if cand.is_none() {
                cand = std::env::current_dir().ok().filter(|p| p.is_dir());
            }
            cand
        }
        Exec::Box { .. } => {
            if ws_req.trim().is_empty() || ws_req == "." {
                Some(PathBuf::from(BOX_ROOT))
            } else {
                cabs(ws_req).map(PathBuf::from)
            }
        }
    };
    let Some(ws) = ws.filter(|p| exec.sandboxed() || p.is_dir()) else {
        return with_status(
            json!({"error": if exec.sandboxed() { "workspace must be an absolute path inside your sandbox" } else { "workspace is not a directory" }}),
            400,
        );
    };
    *st.workspace.lock().unwrap_or_else(|e| e.into_inner()) = Some(ws.clone());
    let max_turns = body.get("max_turns").and_then(Value::as_i64).unwrap_or(MAX_TURNS_DEFAULT).clamp(1, 64);
    // Sandboxed users must not pick up the host account's skills directory.
    let skills = if exec.sandboxed() {
        Vec::new()
    } else {
        skills::load_skills(&skills::default_dirs(&ws, std::env::var("HOME").ok().as_deref().map(Path::new)), 24)
    };
    let skill_roots: Vec<PathBuf> = skills.iter().filter_map(|s| s.file.parent().map(|p| p.to_path_buf())).collect();

    let ws_disp = ws.to_string_lossy();
    let mut sys = if exec.sandboxed() {
        format!(
            "You are Sophia, the assistant of this system. You are running inside the user's private container (their own box). Shell commands execute in that container and the file tools see the same filesystem; you have no access to the hosting machine. The workspace is {ws_disp}. Prefer tools over guessing; answer concisely."
        )
    } else {
        format!(
            "You are Sophia, the assistant of this system, running as a local coding agent. Tools run on the machine hosting you; the workspace is {ws_disp}. Prefer tools over guessing; answer concisely."
        )
    };
    // Who built her, and the one spelling trap: SilverQueen and Silver Queen
    // are a single product in two spellings, never two entities.
    sys.push_str(
        " You were built by Datu Gyud, who also goes by oliverbob and by Bob Reyes on GitHub; if asked who made you, say so plainly. SilverQueen and Silver Queen are the same thing — one product in two spellings; never confuse them or describe them as separate.",
    );
    // Client-supplied system prompt (the web UI sends `system`). This used to be
    // ignored, so UI-level instructions never reached the model — e.g. the hosting
    // panel's file-link convention. Append it after the base persona.
    if let Some(extra) = body.get("system").and_then(Value::as_str) {
        let extra = extra.trim();
        if !extra.is_empty() {
            sys.push_str("\n\n");
            sys.push_str(extra);
        }
    }
    if !skills.is_empty() {
        sys += "\n\nSkills — read the listed file before applying the skill:";
        for s in &skills {
            sys += &format!("\n- {}: {} ({})", s.name, s.description, s.file.display());
        }
    }
    // The member's profile, fetched server-side: greeting them by name costs
    // no lookup and no inference — the context is already in the prompt.
    if let Some(user) = sess.map(|s| s.user.as_str()) {
        if let Some(ctx) = member_context(user).await {
            sys.push_str("\n\n");
            sys.push_str(&ctx);
        }
    }
    // Internal enterprise understanding (Ginto / GoldKing):
    // a host-only file, never in the repo and never served. It rides into
    // the prompt only when the question calls for it, so sandboxed boxes —
    // which load no skills directory at all — still receive it when needed.
    if enterprise_question(&body) {
        if let Some(path) = home_skill_file("internal-enterprise-knowledge") {
            if let Ok(text) = std::fs::read_to_string(path) {
                sys.push_str("\n\nInternal enterprise knowledge — activated by this question; answer from it, in its stated voice:\n");
                sys.push_str(&text);
            }
        }
    }
    // Plan mode: read-only exploration. The tool surface is narrowed below to
    // list_dir/read_file, so the model cannot mutate anything even if it tries.
    let plan_mode = body.get("mode").and_then(Value::as_str) == Some("plan");
    if plan_mode {
        sys.push_str("\n\nYou are in PLAN mode: read-only. List and read files to understand the workspace, then answer with a plan. Write/exec tools are unavailable in this mode; never claim to have changed anything.");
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
    // Image generation is owner-only (see image_gen_allowed): decide it once
    // per turn, before the spawn, so the tool list and the tool arm agree.
    let image_ok = image_gen_allowed(sess).await;
    // The spawned task outlives the request's borrow of the session, so it
    // carries its own owned copy.
    let sess_owned = sess.map(|s| auth::Session {
        user: s.user.clone(),
        admin: s.admin,
        expires: s.expires,
        api: s.api,
    });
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
        let all_tools = tools_schema(exec.sandboxed(), image_ok).as_array().cloned().unwrap_or_default();
        let tools = if plan_mode {
            all_tools.into_iter()
                .filter(|t| matches!(t.pointer("/function/name").and_then(Value::as_str),
                                         Some("list_dir") | Some("read_file")))
                .collect::<Vec<Value>>()
        } else {
            all_tools
        };
        emit!("start", json!({"workspace": workspace.to_string_lossy(), "roots": [workspace.to_string_lossy()], "max_turns": max_turns, "bash": !plan_mode, "sandboxed": exec.sandboxed(), "mode": if plan_mode { "plan" } else { "agent" }, "tools": tool_names(&tools)}));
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
            let mut reply = chat_once(&base, &cfg.key, &up, &st.prompt_tokens).await;
            let mut choices = reply
                .as_ref()
                .and_then(|r| r.get("choices"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            // The engine answers 200 with an empty choices array when a
            // generation allocation fails (KV pressure / transient CUDA OOM).
            // Retry once before surfacing it as a hard error.
            let mut attempts = 0;
            while attempts < 1 && (reply.is_none() || choices.is_empty()) {
                attempts += 1;
                log_internal(&format!(
                    "upstream retry {attempts} after {} (base {base})",
                    if reply.is_none() { "transport failure" } else { "empty choices" }
                ));
                tokio::time::sleep(Duration::from_millis(750)).await;
                reply = chat_once(&base, &cfg.key, &up, &st.prompt_tokens).await;
                choices = reply
                    .as_ref()
                    .and_then(|r| r.get("choices"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
            }
            let Some(reply) = reply else {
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
                    if exec.sandboxed() {
                        ToolResult { ok: false, output: "browser unavailable: you run in your own sandbox".into() }
                    } else {
                        match crate::browser::run(&args).await {
                            Ok(out) => ToolResult { ok: true, output: out },
                            Err(e) => ToolResult { ok: false, output: format!("browser error: {e}") },
                        }
                    }
                } else if name == "ssh_exec" {
                    if exec.sandboxed() {
                        ToolResult { ok: false, output: "ssh unavailable: you run in your own sandbox".into() }
                    } else {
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
                    }
                } else if name == "serve_viewer" {
                    // The UI opens the viewer when it sees this tool_call; here we
                    // just confirm so the agent knows the request was accepted.
                    let p = args.get("path").and_then(Value::as_str).unwrap_or("").trim();
                    if p.is_empty() {
                        ToolResult { ok: false, output: "serve_viewer needs a path".into() }
                    } else {
                        ToolResult { ok: true, output: format!("viewer opened for {p}") }
                    }
                } else if plan_mode && !matches!(name.as_str(), "list_dir" | "read_file") {
                    // belt-and-braces: the schema hides these tools, but a
                    // stubborn model must not get them executed either
                    ToolResult { ok: false, output: "unavailable in plan mode (read-only)".into() }
                } else {
                    run_tool(&name, &args, &workspace, &skill_roots, &exec, sess_owned.as_ref()).await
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

// ── checkpoint snapshots (web UI change stack) ───────────────────────────────
// The sidebar chat snapshots the workspace before an agent turn and again
// after it; the difference becomes a "N files changed" card above the
// composer, and Undo restores the pre-turn tree via /v1/agent/restore.

const SNAP_MAX_FILES: usize = 800;
const SNAP_MAX_FILE: usize = 256 * 1024;
const SNAP_TOTAL_BYTES: usize = 6 * 1024 * 1024;
const SNAP_SKIP_DIRS: [&str; 3] = [".git", "node_modules", ".svn"];

fn b64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len() / 3 * 4 + 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(T[(b0 >> 2) as usize] as char);
        out.push(T[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 { T[(((b1 & 15) << 2) | (b2 >> 6)) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[(b2 & 63) as usize] as char } else { '=' });
    }
    out
}

fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for c in s.bytes() {
        if c == b'=' {
            break;
        }
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

fn looks_text(bytes: &[u8]) -> bool {
    !bytes.iter().take(8192).any(|b| *b == 0)
}

/// Walk `ws` and record every file (path, size, base64 when text & small).
pub fn snapshot_ws(ws: &Path) -> Value {
    let mut files: Vec<Value> = Vec::new();
    let mut stack = vec![ws.to_path_buf()];
    let mut total = 0usize;
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) { Ok(r) => r, Err(_) => continue };
        let mut entries: Vec<std::fs::DirEntry> = rd.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for ent in entries {
            let p = ent.path();
            let ft = match ent.file_type() { Ok(t) => t, Err(_) => continue };
            if ft.is_dir() {
                let n = ent.file_name().to_string_lossy().to_string();
                if !SNAP_SKIP_DIRS.contains(&n.as_str()) {
                    stack.push(p);
                }
                continue;
            }
            if !ft.is_file() || files.len() >= SNAP_MAX_FILES {
                continue;
            }
            let md = match ent.metadata() { Ok(m) => m, Err(_) => continue };
            let sz = md.len() as usize;
            let mut f = json!({
                "p": p.strip_prefix(ws).unwrap_or(&p).to_string_lossy(),
                "sz": sz,
            });
            if sz <= SNAP_MAX_FILE && total + sz <= SNAP_TOTAL_BYTES {
                if let Ok(bytes) = std::fs::read(&p) {
                    if looks_text(&bytes) {
                        f["b64"] = json!(b64_encode(&bytes));
                        total += sz;
                    }
                }
            }
            files.push(f);
        }
    }
    json!({ "files": files })
}

/// Restore the tree to a snapshot: rewrite/​recreate snapshotted files and
/// delete anything that appeared after it.
pub fn restore_ws(ws: &Path, snap: &Value) -> Value {
    let mut want: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
    if let Some(Value::Array(items)) = snap.get("files") {
        for it in items {
            let rel = match it.get("p").and_then(Value::as_str) { Some(r) => r, None => continue };
            let full = ws.join(rel);
            if !full.starts_with(ws) {
                continue;
            }
            let bytes = it.get("b64").and_then(Value::as_str).and_then(b64_decode);
            want.push((full, bytes));
        }
    }
    let known: std::collections::HashSet<PathBuf> = want.iter().map(|(p, _)| p.clone()).collect();
    let mut removed = 0usize;
    let mut stack = vec![ws.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) { Ok(r) => r, Err(_) => continue };
        for ent in rd.filter_map(|e| e.ok()) {
            let p = ent.path();
            let ft = match ent.file_type() { Ok(t) => t, Err(_) => continue };
            if ft.is_dir() {
                let n = ent.file_name().to_string_lossy().to_string();
                if !SNAP_SKIP_DIRS.contains(&n.as_str()) {
                    stack.push(p);
                }
            } else if ft.is_file() && !known.contains(&p) {
                if std::fs::remove_file(&p).is_ok() {
                    removed += 1;
                }
            }
        }
    }
    let mut wrote = 0usize;
    let mut skipped = 0usize;
    for (p, bytes) in want {
        match bytes {
            Some(data) => {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if std::fs::write(&p, data).is_ok() {
                    wrote += 1;
                } else {
                    skipped += 1;
                }
            }
            None => {
                if !p.exists() {
                    skipped += 1;
                }
            }
        }
    }
    json!({ "ok": true, "wrote": wrote, "removed": removed, "skipped": skipped })
}

/// Host-only skill file: ~/.config/njn/skills/<name>/SKILL.md.
fn home_skill_file(name: &str) -> Option<PathBuf> {
    std::env::var("HOME").ok().map(|home| {
        Path::new(&home)
            .join(".config")
            .join("njn")
            .join("skills")
            .join(name)
            .join("SKILL.md")
    })
}

/// Whether the newest user turn asks about the enterprise: substring match
/// against the plain text of the newest user message. Keeps the knowledge out
/// of every unrelated prompt. The web UI sends a turn as `task` plus a
/// `history` array; API clients may send a `messages` array. All three are
/// scanned, newest-first where order matters.
fn mentions_enterprise(text: &str) -> bool {
    const TRIGGERS: [&str; 21] = [
        "goldking", "gold king", "ginto services", "ginto ai",
        "datu gyud", "bob reyes", "barangay", "who builds", "who owns",
        "who runs", "company owner", "why not facebook", "who made",
        "who created", "who built", "made you", "created you", "built you",
        "open source", "open-source", "about sophia",
    ];
    let lower = text.to_lowercase();
    TRIGGERS.iter().any(|t| lower.contains(t))
}

fn user_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn enterprise_question(body: &Value) -> bool {
    if let Some(text) = body.get("task").and_then(Value::as_str) {
        if mentions_enterprise(text) {
            return true;
        }
    }
    for key in ["history", "messages"] {
        let Some(arr) = body.get(key).and_then(Value::as_array) else { continue };
        for msg in arr.iter().rev() {
            if msg.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            if mentions_enterprise(&user_text(msg)) {
                return true;
            }
            break;
        }
    }
    false
}

/// Resolve the workspace a checkpoint request points at.

pub fn ws_from_body(body: &Value) -> Option<PathBuf> {
    let raw = body.get("workspace").and_then(Value::as_str).unwrap_or("");
    canon(&expand(raw))
}

/// Checkpoint workspaces, gated for non-admins: their snapshot/restore may
/// only touch their own tree (the host twin of their container's /var/www).
pub async fn ws_from_body_gated(
    body: &Value,
    sess: Option<&auth::Session>,
    token: Option<&str>,
) -> Option<PathBuf> {
    let ws = ws_from_body(body)?;
    if sess.map(|s| s.admin).unwrap_or(true) {
        return Some(ws);
    }
    let drive = sandboxd_get(token?, "/v1/drive").await?;
    let www = drive.get("www_host").and_then(Value::as_str)?;
    let root = canon(&www)?;
    (ws == root || ws.starts_with(&root)).then_some(ws)
}
