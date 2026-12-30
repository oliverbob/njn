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
#[cfg(local_extras)]
mod extras;

/// Neutral hook: charge `cost` credits for storage beyond headroom.
/// True when charged. No-op path never reaches here (cfg-gated at call site).
#[cfg(local_extras)]
pub fn extras_charge(user: &str, cost: f64) -> bool {
    extras::storage_charge(user, cost)
}

/// Whether this session may use the generation tools at all.
async fn image_gen_allowed(sess: Option<&auth::Session>) -> bool {
    // Any signed-in session may generate — owner, member, or sandboxed box.
    // Unauthenticated callers have no session at all, so they are excluded by
    // construction.
    sess.is_some()
}

/// Private-deployment hook for the license gate: usernames listed in
/// SOPHIA_LICENSE_EXEMPT_USERS (process env, else the .env file via
/// env_value — both gitignored/private) may use the generation tools on an
/// unlicensed install. Unset = no exemption (production behavior).
fn license_exempt(user: Option<&str>) -> bool {
    let Some(u) = user.map(str::trim).filter(|s| !s.is_empty()) else { return false };
    let list = match std::env::var("SOPHIA_LICENSE_EXEMPT_USERS") {
        Ok(v) => v,
        Err(_) => match env_value("SOPHIA_LICENSE_EXEMPT_USERS") {
            Some(v) => v,
            None => return false,
        },
    };
    list.split(',').any(|e| e.trim() == u)
}

pub fn repo_root() -> std::path::PathBuf {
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

/// Ten-minute cache of member display names, shared by the greeting path,
/// the admin user list and the name filter behind it. Misses are not stored:
/// a transient blip must not pin a fallback for ten minutes.
static NAME_CACHE: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, (std::time::Instant, String)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Cached display name without hitting the service (the filter behind the
/// admin user list uses this so a search never waits on the network).
pub(crate) fn member_name_peek(user: &str) -> Option<String> {
    let g = NAME_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    g.get(user).and_then(|(at, v)| {
        if at.elapsed() < Duration::from_secs(600) { Some(v.clone()) } else { None }
    })
}

/// The member's display name (handle as fallback) — what
/// greetings should call them by. None when the service is unreachable.
pub(crate) async fn member_display_name(user: &str) -> Option<String> {
    let uuid = uuid_from_username(user)?;
    let key = stats_key()?;
    let base = stats_base()?;
    {
        let g = NAME_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, v)) = g.get(user) {
            if at.elapsed() < Duration::from_secs(600) {
                return Some(v.clone());
            }
        }
    }
    let mut v: Option<String> = None;
    for attempt in 0..2 {
        // The users console resolves everyone at once; a burst can trip a
        // single timeout, so one retry keeps a transient miss from showing a
        // hash where a person belongs.
        let client = match reqwest::Client::builder().timeout(Duration::from_secs(4)).build() {
            Ok(c) => c,
            Err(_) => break,
        };
        let fetched = match client
            .get(format!("{base}/user/{uuid}"))
            .header("X-Sophia-Stats-Key", key.as_str())
            .send()
            .await
        {
            Ok(r) => r,
            Err(_) => {
                if attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    continue;
                }
                break;
            }
        };
        if !fetched.status().is_success() {
            break;
        }
        let body: Value = match fetched.json().await {
            Ok(b) => b,
            Err(_) => break,
        };
        let body = body.get("data").unwrap_or(&body);
        let p = body.get("profile").unwrap_or(&Value::Null);
        v = p
            .get("display_name")
            .and_then(Value::as_str)
            .or_else(|| p.get("handle").and_then(Value::as_str))
            .map(|s| s.to_string());
        if v.is_some() {
            break;
        }
    }
    if let Some(nm) = v.clone() {
        let mut c = NAME_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        c.insert(user.to_string(), (std::time::Instant::now(), nm));
    }
    v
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

// ── Sophia price list ────────────────────────────────────────────────────────
// Every price is in credits and every field is admin-tunable (Settings →
// generation credits), persisted in drive/rates.json, effective for every
// later generation or chat turn — no restart. 1 USDT = credits_per_usdt
// credits (default 60). New users hold new_user_credits free. Failures are
// never charged and fractional credits are tracked (nothing rounds up).
//
// Published defaults:
//   images   standard 2 · HD 4 · edit-with-reference 3
//   video/s  360p 2 · 480p 4 · 720p 8 · avatar 360p 2
//   music    5 up to 60s, +2 per extra 30s · voice 2 per 1k chars
//   text/1M  chat in 12 / out 60 · code in 30 / out 150
//   search   1 per search

#[derive(Clone)]
pub struct Rates {
    pub credits_per_usdt: f64,
    pub new_user_credits: f64,
    pub image_std: f64,
    pub image_hd: f64,
    pub image_edit: f64,
    pub video_360p: f64,
    pub video_480p: f64,
    pub video_720p: f64,
    pub avatar_360p: f64,
    pub video_default_res: String,
    pub video_min_secs: u32,
    pub video_max_secs: u32,
    pub music_base_60s: f64,
    pub music_extra_30s: f64,
    pub voice_per_1k: f64,
    pub chat_in_1m: f64,
    pub chat_out_1m: f64,
    pub code_in_1m: f64,
    pub code_out_1m: f64,
    pub text_tier: String,
    pub search: f64,
}

impl Default for Rates {
    fn default() -> Self {
        Rates {
            credits_per_usdt: 60.0,
            new_user_credits: 20.0,
            image_std: 2.0,
            image_hd: 4.0,
            image_edit: 3.0,
            video_360p: 2.0,
            video_480p: 4.0,
            video_720p: 8.0,
            avatar_360p: 2.0,
            video_default_res: "720p".into(),
            video_min_secs: 3,
            video_max_secs: 15,
            music_base_60s: 5.0,
            music_extra_30s: 2.0,
            voice_per_1k: 2.0,
            chat_in_1m: 12.0,
            chat_out_1m: 60.0,
            code_in_1m: 30.0,
            code_out_1m: 150.0,
            text_tier: "chat".into(),
            search: 1.0,
        }
    }
}

impl Rates {
    /// Credits per second for a video resolution tag.
    pub fn video_rate(&self, res: &str) -> f64 {
        match res {
            "360p" => self.video_360p,
            "480p" => self.video_480p,
            _ => self.video_720p,
        }
    }
    /// A track costs the base rate up to 60s, then one extra block per
    /// started 30s (61s → base + 1, 120s → base + 2).
    pub fn music_cost(&self, secs: u32) -> f64 {
        if secs <= 60 {
            self.music_base_60s
        } else {
            self.music_base_60s + (((secs - 60) as f64 / 30.0).ceil()) * self.music_extra_30s
        }
    }
    /// Credits for a completion at the configured text tier.
    pub fn text_cost(&self, in_tok: u64, out_tok: u64) -> f64 {
        let (ri, ro) = if self.text_tier == "code" {
            (self.code_in_1m, self.code_out_1m)
        } else {
            (self.chat_in_1m, self.chat_out_1m)
        };
        (in_tok as f64 / 1_000_000.0) * ri + (out_tok as f64 / 1_000_000.0) * ro
    }
}

// (field, min, max) clamps for every numeric knob — enforced on read AND
// write, so a hand-edited rates.json can never produce nonsense.
const RATE_FIELDS: [(&str, f64, f64); 19] = [
    ("credits_per_usdt", 0.1, 100_000.0),
    ("new_user_credits", 0.0, 1_000_000.0),
    ("image_std", 0.0, 100_000.0),
    ("image_hd", 0.0, 100_000.0),
    ("image_edit", 0.0, 100_000.0),
    ("video_360p", 0.0, 100_000.0),
    ("video_480p", 0.0, 100_000.0),
    ("video_720p", 0.0, 100_000.0),
    ("avatar_360p", 0.0, 100_000.0),
    ("video_min_secs", 1.0, 60.0),
    ("video_max_secs", 1.0, 600.0),
    ("music_base_60s", 0.0, 100_000.0),
    ("music_extra_30s", 0.0, 100_000.0),
    ("voice_per_1k", 0.0, 100_000.0),
    ("chat_in_1m", 0.0, 100_000.0),
    ("chat_out_1m", 0.0, 100_000.0),
    ("code_in_1m", 0.0, 100_000.0),
    ("code_out_1m", 0.0, 100_000.0),
    ("search", 0.0, 100_000.0),
];

fn rate_clamp(k: &str, n: f64) -> f64 {
    RATE_FIELDS
        .iter()
        .find(|(f, _, _)| *f == k)
        .map(|(_, lo, hi)| n.clamp(*lo, *hi))
        .unwrap_or(n)
}

fn rates_path() -> std::path::PathBuf {
    repo_root().join("drive/rates.json")
}

/// Current price list: drive/rates.json when present, else defaults.
pub fn rates() -> Rates {
    let mut r = Rates::default();
    let Ok(txt) = std::fs::read_to_string(rates_path()) else { return r };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else { return r };
    macro_rules! num {
        ($f:ident) => {
            if let Some(n) = v.get(stringify!($f)).and_then(Value::as_f64) {
                r.$f = rate_clamp(stringify!($f), n);
            }
        };
    }
    num!(credits_per_usdt);
    num!(new_user_credits);
    num!(image_std);
    num!(image_hd);
    num!(image_edit);
    num!(video_360p);
    num!(video_480p);
    num!(video_720p);
    num!(avatar_360p);
    num!(music_base_60s);
    num!(music_extra_30s);
    num!(voice_per_1k);
    num!(chat_in_1m);
    num!(chat_out_1m);
    num!(code_in_1m);
    num!(code_out_1m);
    num!(search);
    if let Some(n) = v.get("video_min_secs").and_then(Value::as_f64) {
        r.video_min_secs = rate_clamp("video_min_secs", n) as u32;
    }
    if let Some(n) = v.get("video_max_secs").and_then(Value::as_f64) {
        r.video_max_secs = rate_clamp("video_max_secs", n) as u32;
    }
    let res = v.get("video_default_res").and_then(Value::as_str).unwrap_or("");
    if matches!(res, "360p" | "480p" | "720p") {
        r.video_default_res = res.to_string();
    }
    let tier = v.get("text_tier").and_then(Value::as_str).unwrap_or("");
    if matches!(tier, "chat" | "code") {
        r.text_tier = tier.to_string();
    }
    r
}

pub fn rates_dump() -> Value {
    let r = rates();
    json!({
        "credits_per_usdt": r.credits_per_usdt,
        "new_user_credits": r.new_user_credits,
        "image_std": r.image_std,
        "image_hd": r.image_hd,
        "image_edit": r.image_edit,
        "video_360p": r.video_360p,
        "video_480p": r.video_480p,
        "video_720p": r.video_720p,
        "avatar_360p": r.avatar_360p,
        "video_default_res": r.video_default_res,
        "video_min_secs": r.video_min_secs,
        "video_max_secs": r.video_max_secs,
        "music_base_60s": r.music_base_60s,
        "music_extra_30s": r.music_extra_30s,
        "voice_per_1k": r.voice_per_1k,
        "chat_in_1m": r.chat_in_1m,
        "chat_out_1m": r.chat_out_1m,
        "code_in_1m": r.code_in_1m,
        "code_out_1m": r.code_out_1m,
        "text_tier": r.text_tier,
        "search": r.search,
    })
}

/// Admin patch: only the keys present change, values are clamped, the write
/// is atomic, and every later generation or chat turn bills at the new rates.
pub fn rates_set(patch: &Value) -> Result<(), String> {
    let obj = patch.as_object().ok_or("expected a JSON object")?;
    if obj.is_empty() {
        return Err("no fields to change".into());
    }
    let mut v = rates_dump();
    for (k, val) in obj {
        if v.get(k).is_none() {
            return Err(format!("unknown field {k}"));
        }
        match k.as_str() {
            "video_default_res" => {
                let s = val.as_str().unwrap_or("");
                if !matches!(s, "360p" | "480p" | "720p") {
                    return Err("video_default_res must be 360p, 480p or 720p".into());
                }
                v[k] = json!(s);
            }
            "text_tier" => {
                let s = val.as_str().unwrap_or("");
                if !matches!(s, "chat" | "code") {
                    return Err("text_tier must be chat or code".into());
                }
                v[k] = json!(s);
            }
            _ => {
                let n = val.as_f64().ok_or_else(|| format!("{k} must be a number"))?;
                v[k] = json!(rate_clamp(k, n));
            }
        }
    }
    let txt = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?;
    let tmp = rates_path().with_extension("tmp");
    std::fs::write(&tmp, txt).map_err(|e| format!("write: {e}"))?;
    std::fs::rename(&tmp, rates_path()).map_err(|e| format!("rename: {e}"))?;
    Ok(())
}

// ── credit balances ──────────────────────────────────────────────────────────
// Persistent per-user balances (fractional credits), kept in the quota book
// under "balances". A user without an entry holds new_user_credits free.
// Spend happens on success only; admin grants add or subtract.

pub fn balance(user: &str) -> f64 {
    let (_day, v) = quota_read();
    v0(user, &v).unwrap_or_else(|| rates().new_user_credits)
}

fn v0(user: &str, v: &Value) -> Option<f64> {
    v.get("balances")
        .and_then(|b| b.get(user))
        .and_then(Value::as_f64)
}

pub fn balance_check(user: &str, cost: f64) -> (bool, f64) {
    let b = balance(user);
    (b + 1e-9 >= cost, b)
}

fn balance_write(user: &str, f: impl FnOnce(f64) -> f64) -> Result<(), String> {
    let (_day, mut v) = quota_read();
    if !v.is_object() {
        v = json!({});
    }
    if v.get("balances").is_none() {
        v["balances"] = json!({});
    }
    let cur = v0(user, &v).unwrap_or_else(|| rates().new_user_credits);
    v["balances"][user] = json!(f(cur));
    let tmp = quota_path().with_extension("tmp");
    std::fs::write(&tmp, v.to_string()).map_err(|e| format!("write: {e}"))?;
    std::fs::rename(&tmp, quota_path()).map_err(|e| format!("rename: {e}"))
}

pub fn balance_spend(user: &str, cost: f64) {
    if cost > 0.0 {
        let _ = balance_write(user, |b| (b - cost).max(0.0));
    }
}

pub fn balance_grant(user: &str, delta: f64) -> Result<(), String> {
    if !user.is_empty() && delta != 0.0 {
        balance_write(user, move |b| b + delta)?;
    }
    Ok(())
}

pub fn balance_set(user: &str, val: f64) -> Result<(), String> {
    if user.is_empty() {
        return Err("user required".into());
    }
    balance_write(user, move |_| val.max(0.0))
}

pub fn balance_clear(user: &str) -> Result<(), String> {
    let (_day, mut v) = quota_read();
    if let Some(b) = v.get_mut("balances").and_then(Value::as_object_mut) {
        b.remove(user);
    }
    let tmp = quota_path().with_extension("tmp");
    std::fs::write(&tmp, v.to_string()).map_err(|e| format!("write: {e}"))?;
    std::fs::rename(&tmp, quota_path()).map_err(|e| format!("rename: {e}"))
}

pub fn balances_dump() -> Value {
    let (_day, v) = quota_read();
    v.get("balances").cloned().unwrap_or_else(|| json!({}))
}

pub(crate) fn quota_path() -> std::path::PathBuf {
    repo_root().join("drive/image-quota.json")
}

fn quota_day() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0)
}

fn quota_read() -> (u64, Value) {
    let v: Value = std::fs::read_to_string(quota_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    (v.get("day").and_then(Value::as_u64).unwrap_or(0), v)
}

/// Image-only tiers: an object-form limit entry (`{"units": N, "video": false}`,
/// e.g. the $5 USDT bundle) keeps video locked; numeric limits and the default
/// tiers behave as before.
fn quota_video_allowed(user: &str) -> bool {
    let (_day, v) = quota_read();
    let entry = v.get("limits").and_then(Value::as_object).and_then(|m| m.get(user));
    match entry {
        Some(e) if e.is_object() => e.get("video").and_then(Value::as_bool).unwrap_or(true),
        _ => true,
    }
}

/// Shared image-generation core: runs the configured backend order
/// (SOPHIA_IMAGE_BACKENDS) and returns (bytes, ext) for the first success.
/// Used by POST /v1/generate and, on deployments that carry them, by the
/// chat media tools.
pub async fn gen_image_bytes(prompt: &str, image_b64: &[String]) -> Result<(Vec<u8>, String), String> {
    let order: Vec<String> = match env_str("SOPHIA_IMAGE_BACKENDS") {
        Some(s) => {
            let v: Vec<String> = s
                .split(',')
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            if v.is_empty() { vec!["fal".into(), "local".into()] } else { v }
        }
        None => vec!["fal".to_string(), "local".to_string()],
    };
    let mut last = String::from("no image backend configured");
    for be in &order {
        match be.as_str() {
            "fal" => {
                if !env_flag("FAL_ENABLE") { last = "fal: disabled (FAL_ENABLE)".into(); continue; }
                let Some(key) = fal_key() else { last = "fal: FAL_API_KEY not configured".into(); continue; };
                let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(150)).build() else {
                    last = "fal: client unavailable".into(); continue;
                };
                match fal_image_generate(&client, &key, "fal-ai/flux/schnell", prompt).await {
                    Ok((bytes, _u, ext)) => return Ok((bytes, ext)),
                    Err(e) => { last = format!("fal: {e}"); continue; }
                }
            }
            "local" => {
                let Some(url) = env_str("SOPHIA_IMAGE_LOCAL_URL") else { last = "local: no endpoint configured".into(); continue; };
                let quant = env_str("SOPHIA_IMAGE_LOCAL_QUANT").unwrap_or_else(|| "Q2_K".to_string());
                match local_image_generate(&url, &quant, prompt, if image_b64.is_empty() { None } else { Some(image_b64.to_vec()) }).await {
                    Ok((bytes, ext)) => return Ok((bytes, ext)),
                    Err(e) => { last = format!("local: {e}"); continue; }
                }
            }
            other => { last = format!("unknown backend {other}"); continue; }
        }
    }
    Err(last)
}

// ── per-user image library (POST /v1/generate + GET /v1/library) ────────────
pub fn lib_root() -> std::path::PathBuf {
    repo_root().join("drive/library")
}

/// Path-component guard for library owners and file names: alphanumeric plus
/// dot/dash/underscore, no traversal, no separators, bounded length.
pub fn lib_safe(s: &str) -> Option<String> {
    if s.is_empty() || s.len() > 64 || s.contains("..") { return None; }
    if !s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')) { return None; }
    Some(s.to_string())
}

/// Handles carrying a verified badge on the wallet platform, synced into
/// drive/verified.json ({"handles": [...]}); they get the 50/day tier.
fn quota_verified(user: &str) -> bool {
    let Ok(text) = std::fs::read_to_string(repo_root().join("drive/verified.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    v.get("handles")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().any(|h| h.as_str() == Some(user)))
        .unwrap_or(false)
}

/// Record `cost` units against the user for today.
fn quota_bump(user: &str, cost: f64) {
    let (day, mut v) = quota_read();
    if !v.is_object() {
        v = json!({});
    }
    // Day rollover resets only the usage counts — limits and balances live
    // in the same file and must survive.
    if day != quota_day() {
        v["day"] = json!(quota_day());
        v["counts"] = json!({});
    }
    if v.get("counts").and_then(Value::as_object).is_none() {
        v["counts"] = json!({});
    }
    let used = v["counts"].get(user).and_then(Value::as_f64).unwrap_or(0.0);
    v["counts"][user] = json!(used + cost);
    let tmp = quota_path().with_extension("tmp");
    if std::fs::write(&tmp, v.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, quota_path());
    }
}

/// Admin surface over the manual tiers (console → Generation credits).
/// `quota_dump` is the whole file (day / counts / limits) for display;
/// `quota_grant` sets or removes one user's limit entry — `Some(entry)`
/// writes it (e.g. {"units":100,"video":true,"until":<epoch day>}),
/// `None` removes the grant so the verified/default tiers apply again.
pub fn quota_dump() -> Value {
    let mut v = quota_read().1;
    if !v.is_object() {
        v = json!({});
    }
    if v.get("balances").is_none() {
        v["balances"] = json!({});
    }
    v["new_user_credits"] = json!(rates().new_user_credits);
    v
}

pub fn quota_today() -> u64 {
    quota_day()
}

pub fn quota_grant(user: &str, entry: Option<Value>) -> Result<(), String> {
    if user.is_empty() || user.len() > 64 || !user.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.') {
        return Err("invalid user".into());
    }
    let (day, mut v) = quota_read();
    let _ = day;
    if !v.is_object() { v = json!({}); }
    if v.get("limits").and_then(Value::as_object).is_none() {
        v["limits"] = json!({});
    }
    match entry {
        Some(e) => { v["limits"][user] = e; }
        None => { v["limits"].as_object_mut().unwrap().remove(user); }
    }
    let tmp = quota_path().with_extension("tmp");
    std::fs::write(&tmp, v.to_string()).map_err(|e| format!("write: {e}"))?;
    std::fs::rename(&tmp, quota_path()).map_err(|e| format!("rename: {e}"))
}

/// Generation against the local private backend (see .silverqueen/).
/// Shared by the generation tools' audio bed.

/// User-facing failure for image generation. Upstream detail (provider errors,
/// HTTP status, billing state, URLs) goes to the internal log only; the model
/// is told to say just that the service is unavailable — never whose it is or
/// why it failed.
fn image_unavailable(detail: &str) -> ToolResult {
    log_internal(&format!("image-gen: {detail}"));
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
/// The backend in a streaming mode when VRAM is tight (--lowvram/--novram), so the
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
async fn local_image_generate(url: &str, quant: &str, prompt: &str, images: Option<Vec<String>>) -> Result<(Vec<u8>, String), String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| format!("client: {e}"))?;
    let mut body = json!({"prompt": prompt, "quant": quant});
    if let Some(list) = images {
        body["images_b64"] = json!(list);
    }
    let v: Value = client
        .post(url)
        .json(&body)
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
        // Commercial generation tools: always advertised so an unlicensed
        // install answers with the purchase message instead of silence.
        {"type": "function", "function": {"name": "generate_image", "description": "Generate an image from a text prompt and save it into the workspace under generated/. With an `image` path this becomes image-to-image: the prompt describes the transformation of that input image. Uses the local backend when configured, otherwise a hosted provider. The image is shown inline in the chat automatically; the saved path can also be opened with serve_viewer.", "parameters": {"type": "object", "properties": {"prompt": {"type": "string", "description": "what the image should show, or with image: the transformation to apply"}, "image": {"type": "string", "description": "workspace-relative path of an input image to edit (image-to-image)"}, "images": {"type": "array", "items": {"type": "string"}, "description": "workspace-relative paths of MULTIPLE reference images (multi-reference edit; the prompt says how they combine)"}, "model": {"type": "string", "description": "fal model id (default fal-ai/flux/schnell); ignored by the local backend"}, "hd": {"type": "boolean", "description": "render at HD (~2MP) — costs more credits than standard (~1MP)"}}, "required": ["prompt"]}}},
        {"type": "function", "function": {"name": "generate_video", "description": "Generate a short video clip (local video backend) and save it into the workspace under generated/. With an `image` path this becomes image-to-video: the reference image is the first frame and the prompt describes its motion. `seconds` sets the clip length (default ~3.4s, max 15 — billing scales with it). `with_music` adds a synthesized music bed muxed into the clip as an audio track; `still` also saves a poster frame next to the clip. The clip is shown inline in the chat automatically.", "parameters": {"type": "object", "properties": {"prompt": {"type": "string", "description": "what the clip should show; with image, the motion to apply to it"}, "image": {"type": "string", "description": "workspace-relative path of a reference image (image-to-video: the clip starts from it)"}, "seconds": {"type": "number", "description": "clip length in seconds (default ~3.4, max 15)"}, "resolution": {"type": "string", "enum": ["360p", "480p", "720p"], "description": "output resolution tier — higher tiers cost more credits per second (default from the admin price list)"}, "with_music": {"type": "boolean", "description": "synthesize a music bed for the prompt and mux it into the clip (true when the user wants sound, a music video, or 'with audio')"}, "still": {"type": "boolean", "description": "also save a poster still frame (png) of the clip next to it (true when the user wants a still, thumbnail, or cover frame)"}}, "required": ["prompt"]}}},
        {"type": "function", "function": {"name": "generate_music", "description": "Generate a music track (local music backend) and save it into the workspace under generated/. Style tags in `prompt`, optional `lyrics` (omit for instrumental), optional `duration` in seconds. Shown inline in the chat as a playable player. Use for songs, instrumentals, or standalone audio; for a video WITH sound call generate_video with with_music instead of calling both.", "parameters": {"type": "object", "properties": {"prompt": {"type": "string", "description": "style tags / caption describing the track"}, "lyrics": {"type": "string", "description": "optional lyric sheet; omit for an instrumental"}, "duration": {"type": "number", "description": "track length in seconds (default ~60 instrumental, ~120 with lyrics)"}}, "required": ["prompt"]}}},
        {"type": "function", "function": {"name": "blender_render", "description": "Render a short 3D animation from a Blender scene with the vendored Blender skills headless renderer (sophia-blender). Quality tiers: preview = fast EEVEE GPU look (cheapest), standard = 360p Cycles, high = 480p Cycles. Max 10 seconds; renders queue one at a time on the host. The clip is shown inline in the chat automatically. If the user has not picked a tier, offer the choice in your reply first.", "parameters": {"type": "object", "properties": {"file": {"type": "string", "description": "workspace-relative .blend path; omit for an empty studio scene"}, "quality": {"type": "string", "enum": ["preview", "standard", "high"], "description": "preview = fast EEVEE GPU look (cheapest), standard = 360p Cycles, high = 480p Cycles"}, "seconds": {"type": "number", "description": "clip length 1-10 s (default 4)"}}, "required": []}}},
    ]);
    #[cfg(local_extras)]
    extras::withhold_owner_only(&mut tools, image);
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

/// Write generated media bytes to <ws>/generated/<name> — host FS or, for a
/// sandboxed turn, the user's container. Returns false when unwritable.
/// The container path pipes the payload over stdin: argv can't carry it
/// (MAX_ARG_STRLEN caps a single argument at 128 KiB, a PNG is ~1-2 MB).
async fn save_generated(exec: &Exec, ws: &Path, name: &str, bytes: &[u8]) -> bool {
    match exec {
        Exec::Box { container } => {
            use tokio::io::AsyncWriteExt;
            let dir = format!("{}/generated", ws.to_string_lossy());
            let path = format!("{}/generated/{name}", ws.to_string_lossy());
            let mut child = match tokio::process::Command::new(docker_cli())
                .args([
                    "exec", "-i", container, "sh", "-c",
                    &format!("mkdir -p {} && base64 -d > {}", shq(&dir), shq(&path)),
                ])
                .env("DOCKER_HOST", auth::docker_host_default())
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                Ok(c) => c,
                Err(_) => return false,
            };
            let payload = b64_encode(bytes);
            let write = async {
                if let Some(mut sin) = child.stdin.take() {
                    let _ = sin.write_all(payload.as_bytes()).await;
                }
                child.wait().await
            };
            matches!(
                tokio::time::timeout(Duration::from_secs(30), write).await,
                Ok(Ok(st)) if st.success()
            ) || {
                eprintln!("[save_generated] box branch ws={} container={}", ws.display(), container);
                false
            }
        }
        Exec::Host => {
            let gen = ws.join("generated");
            match std::fs::create_dir_all(&gen)
                .and_then(|()| std::fs::write(gen.join(name), bytes))
            {
                Ok(()) => true,
                Err(e) => {
                    // A stale/poisoned workspace state (e.g. a root-owned dir)
                    // must not turn a generated image into a failure: fall back
                    // to the server's own directory rather than dropping it.
                    eprintln!("[save_generated] host ws={} err={e}; retrying under cwd", ws.display());
                    let alt = std::env::current_dir().unwrap_or_else(|_| ws.to_path_buf());
                    std::fs::create_dir_all(alt.join("generated"))
                        .and_then(|()| std::fs::write(alt.join("generated").join(name), bytes))
                        .is_ok()
                }
            }
        }
    }
}

/// MIME type for generated media, by kind + file extension.
fn media_mime(kind: &str, ext: &str) -> &'static str {
    match (kind, ext) {
        ("video", _) => "video/mp4",
        (_, "jpg") | (_, "jpeg") => "image/jpeg",
        (_, "webp") => "image/webp",
        _ => "image/png",
    }
}

/// Blender turntable/scene render: runs the `sophia-blender` host binary
/// (queue + caps live there), attaches the mp4 for inline chat playback and
/// charges credits on production installs (the balance primitives are public;
/// the spend is gated behind `local_extras` so public builds stay free).
async fn blender_render_tool(
    args: &Value,
    ws: &Path,
    exec: &Exec,
    sess: Option<&auth::Session>,
    media_out: &mut Option<Value>,
) -> ToolResult {
    let uid = sess.map(|s| s.user.clone()).unwrap_or_else(|| "anon".into());
    let adm = sess.map(|s| s.admin).unwrap_or(false);
    let _ = (&uid, &adm);
    let quality = args
        .get("quality")
        .and_then(Value::as_str)
        .filter(|q| matches!(*q, "preview" | "standard" | "high"))
        .unwrap_or("standard")
        .to_string();
    let secs = args.get("seconds").and_then(Value::as_u64).unwrap_or(4).clamp(1, 10);
    let r = rates();
    let cost = if quality == "preview" {
        r.video_360p
    } else {
        secs as f64 * r.video_rate(if quality == "high" { "480p" } else { "360p" })
    };
    #[cfg(local_extras)]
    if !adm {
        let (ok, bal) = balance_check(&uid, cost);
        if !ok {
            return ToolResult {
                ok: false,
                output: format!(
                    "this render costs {cost} credits ({secs}s of {quality}); your balance is {bal:.2} — top up or ask an admin to add credits"
                ),
            };
        }
    }
    let bin: Option<PathBuf> = std::env::var_os("SOPHIA_BLENDER_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            if let Ok(path) = std::env::var("PATH") {
                for dir in std::env::split_paths(&path) {
                    let cand = dir.join("sophia-blender");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
            let home = std::env::var_os("HOME").map(PathBuf::from)?;
            let cand = home.join(".local").join("bin").join("sophia-blender");
            cand.is_file().then_some(cand)
        });
    let Some(bin) = bin else {
        return ToolResult {
            ok: false,
            output: "sophia-blender host binary not found — run `sophia install blender-skills` on this host".into(),
        };
    };
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let tmp_out = std::env::temp_dir().join(format!("sophia-blender-{ts}.mp4"));
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.arg("render")
        .arg("--quality")
        .arg(&quality)
        .arg("--seconds")
        .arg(secs.to_string())
        .arg("--out")
        .arg(&tmp_out);
    match args.get("file").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        Some(rel) => {
            let p = ws.join(rel);
            if !p.is_file() {
                return ToolResult { ok: false, output: format!("blender_render: no such workspace file: {rel}") };
            }
            cmd.arg("--blend").arg(p);
        }
        None => {
            cmd.arg("--empty");
        }
    }
    cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    let spawned = tokio::time::timeout(std::time::Duration::from_secs(900), cmd.output()).await;
    let out = match spawned {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => return ToolResult { ok: false, output: format!("blender_render spawn: {e}") },
        Err(_) => return ToolResult { ok: false, output: "blender_render timed out (900s)".into() },
    };
    let rec: Value = serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim())
        .unwrap_or_else(|_| json!({"ok": false, "error": "unparseable render output"}));
    if rec.get("ok").and_then(Value::as_bool) != Some(true) {
        let err = rec.get("error").and_then(Value::as_str).unwrap_or("render failed");
        return ToolResult { ok: false, output: err.to_string() };
    }
    let bytes = match std::fs::read(&tmp_out) {
        Ok(b) => b,
        Err(e) => return ToolResult { ok: false, output: format!("rendered but output unreadable: {e}") },
    };
    let _ = std::fs::remove_file(&tmp_out);
    let name = format!("blender-{ts}.mp4");
    if !save_generated(exec, ws, &name, &bytes).await {
        return ToolResult { ok: false, output: "rendered but could not be saved into the workspace".into() };
    }
    let rel = format!("generated/{name}");
    let mime = media_mime("video", "mp4");
    let mut mj = json!({
        "kind": "video",
        "mime": mime,
        "label": format!("blender {quality}"),
        "data": format!("data:{mime};base64,{}", b64_encode(&bytes)),
    });
    if matches!(exec, Exec::Box { .. }) {
        mj["ref"] = json!(rel);
    }
    *media_out = Some(mj);
    #[cfg(local_extras)]
    if !adm {
        balance_spend(&uid, cost);
        quota_bump(&uid, cost);
    }
    let _ = std::fs::remove_file(&tmp_out);
    let billed = if adm {
        String::new()
    } else {
        format!(" Charged {cost} credits ({secs}s of {quality}; balance {:.2}).", balance(&uid))
    };
    ToolResult {
        ok: true,
        output: format!("saved to {rel} — shown inline in the chat; serve_viewer (path {rel}) also works.{billed}"),
    }
}

async fn run_tool(
    name: &str,
    args: &Value,
    ws: &Path,
    skill_roots: &[PathBuf],
    exec: &Exec,
    sess: Option<&auth::Session>,
    media_out: &mut Option<Value>,
) -> ToolResult {
    // Commercial gate: image / music / audio / video generation is a
    // licensed feature. Unlicensed installs get the purchase message
    // instead of running the generator. Private-deployment hook: usernames
    // listed in SOPHIA_LICENSE_EXEMPT_USERS (private config, never tracked)
    // pass the gate — owner-run E2E testing on unlicensed installs.
    if matches!(name, "generate_image" | "generate_video" | "generate_music")
        && !crate::license::licensed()
        && !license_exempt(sess.map(|s| s.user.as_str()))
    {
        return ToolResult {
            ok: false,
            output: crate::license::BLOCKED_MSG.into(),
        };
    }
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
    #[cfg(local_extras)]
    if let Some(res) = extras::call(name, args, ws, exec, sess, media_out).await {
        return res;
    }
    // Licensed but no generation backend on this installation: say so
    // plainly instead of falling through to "unknown tool".
    #[cfg(not(local_extras))]
    if matches!(name, "generate_image" | "generate_video" | "generate_music") {
        return ToolResult {
            ok: false,
            output: "generation backend is not configured on this installation.".into(),
        };
    }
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
            // Search is billable: the per-search rate, charged on success.
            let uid = sess.map(|s| s.user.clone()).unwrap_or_else(|| "anon".into());
            let adm = sess.map(|s| s.admin).unwrap_or(false);
            let sr = rates().search;
            let sadm = sess.map(|s| s.admin).unwrap_or(false);
            if !sadm {
                let (ok, bal) = balance_check(&uid, sr);
                if !ok {
                    return ToolResult { ok: false, output: format!("this search costs {sr} credits; your balance is {bal:.2} — top up or ask an admin to add credits") };
                }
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
                        if !sadm {
                            balance_spend(&uid, sr);
                            quota_bump(&uid, sr);
                        }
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
        "blender_render" => blender_render_tool(args, ws, exec, sess, media_out).await,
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
    let mut task = body.get("task").and_then(Value::as_str).unwrap_or("").to_string();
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
                // The box is the user's whole world: only paths under the
                // container's /var/www are accepted. A host path (stale client
                // state, stray client, probe) is refused outright — never
                // clamped, never echoed back, never executed somewhere else.
                match cabs(ws_req) {
                    Some(p) if p == BOX_ROOT || p.starts_with(&format!("{BOX_ROOT}/")) => Some(PathBuf::from(p)),
                    _ => None,
                }
            }
        }
    };
    let Some(ws) = ws.filter(|p| exec.sandboxed() || p.is_dir()) else {
        return with_status(
            json!({"error": if exec.sandboxed() { "workspace must be an absolute path inside your sandbox" } else { "workspace is not a directory" }}),
            400,
        );
    };
    // Storage metering: charge / debt / wipe policy runs at turn start
    // (host turns only; sandboxed boxes meter under their own root).
    if !exec.sandboxed() {
        let uid = sess
            .map(|s| s.user.clone())
            .unwrap_or_else(|| "anon".to_string());
        match crate::storage::evaluate(&uid, &ws) {
            crate::storage::Outcome::Wiped => {
                task = format!(
                    "{task}\n[System note: STORAGE-WIPED — the workspace overran its storage headroom and stayed unpaid for 7 days, so the user's files were deleted. Tell them plainly: back up what they need, top up storage to keep work, top-up options are $5/$10/$50/$100/$1000 in USDT.]"
                );
            }
            crate::storage::Outcome::Debt { gb } => {
                task = format!(
                    "{task}\n[System note: storage debt — {gb} GB over headroom is unpaid at 60 credits/GB. Mention the top-up options ($5/$10/$50/$100/$1000 USDT) if the user asks about space; do not block their work.]"
                );
            }
            crate::storage::Outcome::Free | crate::storage::Outcome::Charged { .. } => {}
        }
    }
    // Persist chat attachments into the workspace so the agent has real paths
    // to reference: image-to-image edits need a file, not just vision pixels.
    if !images.is_empty() {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut saved: Vec<String> = Vec::new();
        for (i, uri) in images.iter().enumerate() {
            let Some((head, b64)) = uri.split_once("base64,") else { continue };
            let Some(bytes) = b64_decode(b64) else { continue };
            let ext = if head.contains("jpeg") { "jpg" } else { "png" };
            let name = format!("att-{secs}-{i}.{ext}");
            if save_generated(&exec, &ws, &name, &bytes).await {
                saved.push(format!("generated/{name}"));
            }
        }
        if !saved.is_empty() {
            #[cfg(local_extras)]
            let note = format!(
                "[System note: the user attached image(s) saved at {}. To edit/compose them, call generate_image with those paths in its \"image\"/\"images\" arguments — pass ALL attached references and describe in the prompt how they combine. For a video request, pass the reference to generate_video's \"image\" argument — the clip animates that image.]",
                saved.join(", ")
            );
            #[cfg(not(local_extras))]
            let note = format!("[System note: the user attached image(s) saved at {}.]", saved.join(", "));
            task = format!("{task}\n{note}");
        }
    }
    // Only host turns move the server's remembered workspace: a sandboxed turn
    // must not steer where the next admin/loopback turn lands.
    if !exec.sandboxed() {
        *st.workspace.lock().unwrap_or_else(|e| e.into_inner()) = Some(ws.clone());
    }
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
    // Attribution is public; deployment-specific branding notes arrive via
    // SOPHIA_BRAND_NOTE (private overlay territory), never hard-coded here.
    sys.push_str(
        " You were built by Datu Gyud, who also goes by oliverbob and by Bob Reyes on GitHub; if asked who made you, say so plainly.",
    );
    let note = brand_note();
    if !note.trim().is_empty() {
        sys.push_str(&note);
    }
    // Media requests go to the media tools (present only on deployments that
    // carry them). Without this the model sometimes "answers" image requests
    // by exploring the filesystem or drawing in bash.
    #[cfg(local_extras)]
    sys.push_str(
        " Media policy: when the user asks to create, draw, generate, imagine, or edit an image, call generate_image; for a video, animation, or clip, call generate_video — pass with_music true when they want sound or a music video, and still true when they also want a poster frame. For a song, track, or standalone audio, call generate_music. One call per media request: never chain extra generate_image/generate_video calls to fake audio or stills. Never fulfill a media request by exploring files, scripting a drawing in bash, or declaring it unavailable before trying the tool once.",
    );
    // Blender scene renders go through the sophia-blender host tool. Offer the
    // quality choice in the reply before burning credits, unless the user
    // already named a tier (or said to just render it).
    sys.push_str(
        " For 3D scene renders, turntables or Blender animations use blender_render. When the user has not picked a quality tier, offer the choice in your reply first: preview (fast EEVEE GPU look, cheapest), standard (360p Cycles), high (480p Cycles); at most 10 seconds, renders queue one at a time. Call blender_render only after the user picks, unless they named a tier or said to just render it (then standard).",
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
    // Internal enterprise understanding: a host-only file, never in the repo
    // and never served. It rides into the prompt only when the question calls
    // for it, so sandboxed boxes — which load no skills directory at all —
    // still receive it when needed.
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
                // Internal detail only: the user-facing surface never carries
                // loopback ports/routes; the full base goes to agent-errors.log.
                log_internal(&format!("upstream chat failed after retries (base {base})"));
                emit!("error", json!({"message": "model backend unavailable — please try again"}));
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
                let mut media: Option<Value> = None;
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
                    run_tool(&name, &args, &workspace, &skill_roots, &exec, sess_owned.as_ref(), &mut media).await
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
                let mut tr_event = json!({"name": name, "ok": tr.ok, "output": shown});
                if let Some(m) = media.take() {
                    // media rides the UI event only — never the model's context
                    tr_event["media"] = m;
                }
                emit!("tool_result", tr_event);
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

/// Read a workspace-relative file from the current exec context: host fs for
/// admin runs, `docker exec cat` inside the sandbox container otherwise.
async fn read_ws_file(exec: &Exec, ws: &Path, rel: &str) -> Option<Vec<u8>> {
    if rel_escape(rel) {
        return None;
    }
    let path = ws.join(rel);
    match exec {
        Exec::Host => std::fs::read(&path).ok(),
        Exec::Box { container } => {
            let out = tokio::process::Command::new(docker_cli())
                .args(["exec", container, "cat", path.to_string_lossy().as_ref()])
                .env("DOCKER_HOST", auth::docker_host_default())
                .output()
                .await
                .ok()?;
            out.status.success().then_some(out.stdout)
        }
    }
}

fn rel_escape(rel: &str) -> bool {
    rel.starts_with('/') || rel.split('/').any(|p| p == "..")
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

/// Deployment-specific branding note — private-overlay territory. Empty
/// unless the deployment sets SOPHIA_BRAND_NOTE (see .overlay/env.sh).
pub fn brand_note() -> String {
    std::env::var("SOPHIA_BRAND_NOTE").unwrap_or_default()
}
/// against the plain text of the newest user message. Keeps the knowledge out
/// of every unrelated prompt. The web UI sends a turn as `task` plus a
/// `history` array; API clients may send a `messages` array. All three are
/// scanned, newest-first where order matters.
fn mentions_enterprise(text: &str) -> bool {
    const TRIGGERS: [&str; 17] = [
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
