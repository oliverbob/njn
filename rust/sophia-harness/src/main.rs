//! sophia-harness — OpenAI-compatible harness proxy (Rust port of tools/harness.cpp).
//!
//! Serves /v1/chat/completions and /v1/models by forwarding to an upstream
//! OpenAI-compatible API (e.g. ollama) over plain HTTP, streaming the SSE back
//! to the caller, and appending a final harness event with generation details
//! (first-byte / total latency, upstream usage). Used by run.sh when no local
//! model weights are present: the harness itself holds no model; every request
//! names the model it wants in the OpenAI `model` field.

mod agent;
mod apikeys;
mod auth;
mod body;
mod browser;
mod invites;
mod license;
mod localmodels;
mod skills;
mod terminal;
mod state;
mod storage;
mod voice;
mod sysinfo;
mod upstream;

use std::convert::Infallible;
use std::io::Write;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use hyper::body::Incoming;
use hyper::{header, Method, Request, Response};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use serde_json::{json, Value};

use body::{one_shot, Chan};
use state::{json_res, with_status, Cfg, Shared, State};

struct Args {
    upstream: String,
    model: String,
    host: String,
    port: u16,
    /// Extra "HOST:PORT" sockets serving the same app (e.g. a loopback-only
    /// mirror of the exposed bind). Repeatable.
    also: Vec<String>,
}

fn parse_args(argv: &[String]) -> Option<Args> {
    let mut args = Args {
        upstream: String::new(),
        model: String::new(),
        host: "127.0.0.1".into(),
        port: 8004,
        also: Vec::new(),
    };
    let mut i = 0;
    while i < argv.len() {
        let next = |name: &str, i: &mut usize| -> Option<String> {
            if *i + 1 >= argv.len() {
                eprintln!("sophia-harness: {name} needs a value");
                std::process::exit(2);
            }
            *i += 1;
            Some(argv[*i].clone())
        };
        match argv[i].as_str() {
            "--upstream" => args.upstream = next("--upstream", &mut i)?,
            "--model" => args.model = next("--model", &mut i)?,
            "--host" => args.host = next("--host", &mut i)?,
            "--port" => {
                let raw = next("--port", &mut i)?;
                args.port = raw.parse().unwrap_or(8004);
            }
            "--also" => args.also.push(next("--also", &mut i)?),
            "-h" | "--help" => {
                println!("usage: sophia-harness [--upstream URL] [--model NAME] [--host H] [--port N] [--also HOST:PORT]");
                std::process::exit(0);
            }
            other => {
                eprintln!("sophia-harness: unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    Some(args)
}

fn cfg_path() -> Option<std::path::PathBuf> {
    std::env::var("HOME").ok().map(|home| std::path::Path::new(&home).join(".config").join("sophia").join("harness-upstream.json"))
}

fn load_cfg_file() -> (String, String) {
    let (mut base, mut model) = (String::new(), String::new());
    let Some(path) = cfg_path() else { return (base, model) };
    let Ok(text) = std::fs::read_to_string(path) else { return (base, model) };
    let Ok(value) = serde_json::from_str::<Value>(&text) else { return (base, model) };
    base = value.get("upstream").and_then(Value::as_str).unwrap_or("").to_string();
    model = value.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    (base, model)
}

fn save_cfg_file(base: &str, model: &str) {
    let Some(path) = cfg_path() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, json!({"upstream": base, "model": model}).to_string());
}

fn own_ips() -> Vec<String> {
    let mut ips = vec!["127.0.0.1".to_string(), "0.0.0.0".into(), "localhost".into()];
    if let Ok(out) = std::process::Command::new("hostname").arg("-I").output() {
        ips.extend(String::from_utf8_lossy(&out.stdout).split_whitespace().map(|s| s.to_string()));
    }
    ips
}

/// Bind-host check: only literal loopback addresses (and "localhost") count
/// as local. Anything else — 0.0.0.0, a LAN IP, an empty host (which binds
/// all interfaces) — is an external bind and forces live mode, so an exposed
/// server never serves functional routes without registered users.
fn bind_is_loopback(host: &str) -> bool {
    match host.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    }
}

/// Ports whose surface stays fully gated even for same-network peers — the
/// exposed proxy. Comma-separated via SOPHIA_GATED_PORTS; default 2020.
fn gated_port(port: u16) -> bool {
    std::env::var("SOPHIA_GATED_PORTS")
        .unwrap_or_else(|_| "2020".to_string())
        .split(',')
        .filter_map(|p| p.trim().parse::<u16>().ok())
        .any(|p| p == port)
}

/// Private-network address (RFC1918, link-local, IPv6 ULA/link-local) — the
/// "same network" check behind same-network trust.
pub(crate) fn private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            o[0] == 10
                || (o[0] == 172 && (16..=31).contains(&o[1]))
                || (o[0] == 192 && o[1] == 168)
                || (o[0] == 169 && o[1] == 254)
        }
        IpAddr::V6(v) => {
            let s = v.segments();
            (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Host-header check for "this request is for the local machine": loopback
/// names with an optional :port. An empty/missing Host counts as local (the
/// peer-address check still applies on top of it).
fn host_header_is_loopback(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    let h = h.split_once("://").map_or(h.as_str(), |(_, r)| r);
    let h = h.rsplit('@').next().unwrap_or("");
    let h = h.split(['/', '?', '#']).next().unwrap_or("");
    match h {
        "" | "localhost" | "127.0.0.1" | "::1" | "[::1]" | "0.0.0.0" => return true,
        _ => {}
    }
    if let Some((rest, port)) = h.rsplit_once(':') {
        if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) {
            return matches!(rest, "localhost" | "127.0.0.1" | "::1" | "[::1]" | "0.0.0.0");
        }
    }
    false
}

/// The documented public surface: reachable without a session from anywhere
/// (health probe, the login pages themselves, static assets, and the
/// self-credentialing /p/ capability URLs). Everything else behind the
/// external gate needs a registered session or the access key.
fn public_surface(method: &Method, path: &str) -> bool {
    *method == Method::GET
        && (path == "/health"
            || path == "/"
            || path == "/live"
            || path == "/register"
            || path == "/users"
            || path.starts_with("/assets/")
            || path.starts_with("/c/")
            || path.starts_with("/p/"))
}

/// First header value (lowercased name) from a lowercased request head.
fn head_header(head: &str, name: &str) -> Option<String> {
    head.lines()
        .find_map(|l| l.strip_prefix(&format!("{name}:")))
        .map(|v| v.trim().to_string())
}

/// Query parameters of the request line ("GET /path?a=b …").
fn head_query(head: &str) -> Vec<(String, String)> {
    head.lines()
        .next()
        .and_then(|l| {
            let path = l.split_whitespace().nth(1)?;
            let q = path.split_once('?')?.1;
            Some(q.split('&').filter_map(|p| p.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect())
        })
        .unwrap_or_default()
}

fn load_web_ui() -> String {
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("NJN_WEB_DIR") {
        paths.push(std::path::Path::new(&dir).join("index.html"));
    }
    paths.push(std::path::Path::new("web/index.html").to_path_buf());
    paths.push(std::path::Path::new("index.html").to_path_buf());
    for path in paths {
        if let Ok(text) = std::fs::read_to_string(path) {
            return with_web_overlay(text);
        }
    }
    String::new()
}

/// Deployments may carry a private UI overlay: SOPHIA_WEB_OVERLAY points at a
/// file whose contents are spliced in before </body>. Unset everywhere else,
/// so the public surface never sees it.
fn with_web_overlay(text: String) -> String {
    let Ok(p) = std::env::var("SOPHIA_WEB_OVERLAY") else { return text };
    let Ok(src) = std::fs::read_to_string(p) else { return text };
    match text.rfind("</body>") {
        Some(i) => format!("{}\n<script>\n{}\n</script>\n{}", &text[..i], src, &text[i..]),
        None => text,
    }
}

fn load_live_ui() -> String {
    load_web_file("live.html")
}

fn load_register_ui() -> String {
    load_web_file("register.html")
}

fn load_users_ui() -> String {
    load_web_file("users.html")
}

fn load_web_file(name: &str) -> String {
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("NJN_WEB_DIR") {
        paths.push(std::path::Path::new(&dir).join(name));
    }
    paths.push(std::path::Path::new("web").join(name));
    paths.push(std::path::PathBuf::from(name));
    for path in paths {
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text;
        }
    }
    String::new()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(uri: &hyper::Uri, name: &str) -> Option<String> {
    uri.query()?.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=')?;
        (key == name).then(|| percent_decode(value))
    })
}

fn auth_header(parts: &hyper::header::HeaderMap) -> Option<String> {
    let raw = parts.get(header::AUTHORIZATION)?.to_str().ok()?;
    Some(raw.strip_prefix("Bearer ").unwrap_or(raw).to_string())
}

/// Map any user string (session name, comchain handle) to a safe library dir.
fn lib_owner_of(user: &str) -> String {
    if let Some(s) = agent::lib_safe(user) { return s; }
    let mut h: u32 = 2166136261;
    for b in user.bytes() { h ^= b as u32; h = h.wrapping_mul(16777619); }
    format!("u{:08x}", h)
}

/// 16 hex chars of OS randomness — the open-link token baked into a generated
/// file's name. Unguessable enough to act as the credential for /v1/lib.
fn lib_token() -> String {
    let mut b = [0u8; 8];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b))
        .is_ok();
    if !ok {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let mut h = t as u64 ^ ((std::process::id() as u64) << 32);
        for i in 0..8 { b[i] = (h & 0xff) as u8; h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); }
    }
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

/// A generated file whose name carries a /v1/lib token: img-<secs>-<16hex>.<ext>
fn lib_tokened(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("img-") else { return false };
    let Some((digits, rest2)) = rest.split_once('-') else { return false };
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) { return false; }
    let Some((tok, ext)) = rest2.rsplit_once('.') else { return false };
    !ext.is_empty() && ext.len() <= 5
        && ext.chars().all(|c| c.is_ascii_alphanumeric())
        && tok.len() == 16 && tok.chars().all(|c| c.is_ascii_hexdigit())
}

async fn read_json(body: Incoming) -> Option<Value> {
    use http_body_util::BodyExt;
    let bytes = body.collect().await.ok()?.to_bytes();
    if bytes.is_empty() {
        return Some(json!({}));
    }
    serde_json::from_slice(&bytes).ok()
}


static VISION_CACHE: std::sync::Mutex<Option<(bool, std::time::Instant)>> = std::sync::Mutex::new(None);

/// Whether the configured model accepts image input, per the engine's own
/// /v1/models metadata (the engine exposes no /stats route, so the merge
/// below never supplies this). Cached for a minute. Shared with the voice
/// call so a camera shot only rides turns the model can actually see.
pub(crate) async fn vision_flag(base: &str, model: &str) -> Option<bool> {
    {
        let g = VISION_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((v, at)) = g.as_ref() {
            if at.elapsed() < std::time::Duration::from_secs(60) {
                return Some(*v);
            }
        }
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .ok()?;
    let res = client
        .get(format!("{}/models", base.trim_end_matches('/')))
        .send()
        .await
        .ok()?;
    if !res.status().is_success() {
        return None;
    }
    let v = res
        .json::<serde_json::Value>()
        .await
        .ok()
        .and_then(|j| {
            j.get("data")?.as_array().map(|arr| {
                arr.iter().any(|m| {
                    let id = m.get("id").and_then(|i| i.as_str()).unwrap_or("");
                    (model.is_empty() || id == model)
                        && m.get("input_modalities")
                            .and_then(|v| v.as_array())
                            .map(|v| v.iter().any(|x| x.as_str() == Some("image")))
                            .unwrap_or(false)
                })
            })
        })
        .unwrap_or(false);
    if let Ok(mut g) = VISION_CACHE.lock() {
        *g = Some((v, std::time::Instant::now()));
    }
    Some(v)
}

/// Recursively blank out string values that carry a host filesystem path.
/// The stats surface is broadcast to every connected client (poll + WS push),
/// and the hosting box's layout — repo root, /home, /srv, /etc, /var — must
/// never ride it, for any visitor.
fn scrub_host_paths(v: &mut serde_json::Value, repo: &str) {
    match v {
        serde_json::Value::Object(m) => {
            for val in m.values_mut() {
                match val {
                    serde_json::Value::String(s) => {
                        if s.contains("/home/")
                            || s.starts_with("/srv/")
                            || s.starts_with("/etc/")
                            || s.starts_with("/var/")
                            || s.starts_with("/root")
                            || (!repo.is_empty() && s.contains(repo))
                        {
                            *val = serde_json::Value::String(String::new());
                        }
                    }
                    other => scrub_host_paths(other, repo),
                }
            }
        }
        serde_json::Value::Array(a) => {
            for val in a.iter_mut() {
                scrub_host_paths(val, repo);
            }
        }
        _ => {}
    }
}

async fn build_stats(st: Shared) -> serde_json::Value {

        let (model, base) = {
            let cfg = st.cfg.lock().expect("cfg lock");
            (cfg.model.clone(), cfg.base.clone())
        };
        let kv_max = sysinfo::kv_max_tokens(&base, &model).await;
        let mut out = json!({
            "model": if model.is_empty() { "harness" } else { model.as_str() },
            "has_vision": false,
            "agent": {"enabled": true},
            "voice": crate::auth::current_env().voice,
            "system": sysinfo::system_stats(),
            "gpu": sysinfo::gpu_stats(),
            "kv": {"used_tokens": st.prompt_tokens.load(Ordering::Relaxed), "max_tokens": kv_max},
            "queue": {"running": st.active.load(Ordering::Relaxed), "waiting": 0},
            "terminal_ws": st.ws_port,
            "voice_ws": if crate::auth::current_env().voice {
                Some(voice::voice_port(st.ws_port))
            } else {
                None
            },
        });
        // The harness IS the production surface: never advertise the GPU's
        // identity there (the engine's own UI on :8003 keeps the full name).
        if let Some(g) = out.get_mut("gpu").and_then(|g| g.as_object_mut()) {
            g.insert("name".to_string(), serde_json::Value::String(String::new()));
        }
        // Vision capability comes from the engine's model metadata (the
        // engine exposes no /stats route to merge it from). Resolve past
        // self-reference first: the configured base may point at us.
        let real = crate::upstream::resolve(&base).await.unwrap_or_else(|| base.clone());
        if let Some(v) = vision_flag(&real, &model).await {
            out["has_vision"] = json!(v);
        }
        // Merge engine-side stats (kv format/capacity, precision, drafter, parking, vision);
        // keep our own system/gpu/queue collectors.
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build();
        if let Ok(client) = client {
            let url = format!("{}/stats", base.trim_end_matches('/'));
            if let Ok(res) = client.get(url).send().await {
                if res.status().is_success() {
                    if let Ok(up) = res.json::<serde_json::Value>().await {
                        if let (Some(obj), Some(upobj)) = (out.as_object_mut(), up.as_object()) {
                            for (k, v) in upobj {
                                // system/gpu/queue: our own collectors win.
                                // agent: the engine's agent object carries its
                                // HOST workspace path — the harness's own
                                // {enabled} marker is what this surface shows.
                                if k == "system" || k == "gpu" || k == "queue" || k == "agent" { continue; }
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
        }
        // Defense in depth: whatever the engine adds tomorrow, no host
        // filesystem path rides the broadcast stats surface.
        scrub_host_paths(&mut out, &agent::repo_root().to_string_lossy());
        return out;
}

/// WebSocket stats push: same JSON as /v1/stats, sent every second so the
/// frontend never polls through the tunnel.
async fn stats_ws(st: Shared, socket: hyper::upgrade::Upgraded) {
    use futures_util::SinkExt;
    use tokio_tungstenite::tungstenite::protocol::Role;
    use tokio_tungstenite::tungstenite::Message;
    let mut ws = tokio_tungstenite::WebSocketStream::from_raw_socket(
        hyper_util::rt::TokioIo::new(socket),
        Role::Server,
        None,
    )
    .await;
    loop {
        let stats = build_stats(st.clone()).await;
        if ws.send(Message::Text(stats.to_string().into())).await.is_err() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
}

// ── registration throttle ───────────────────────────────────────────────────
// Open registration must not become a mass-account faucet: a peer ip may
// create a handful of accounts per window.
static REG_SEEN: std::sync::Mutex<Option<std::collections::HashMap<std::net::IpAddr, (u32, std::time::Instant)>>> =
    std::sync::Mutex::new(None);
const REG_WINDOW: std::time::Duration = std::time::Duration::from_secs(600);
const REG_MAX: u32 = 5;

// ── silverqueen.pro SSO bridge ──────────────────────────────────────────────
// The /home embed on silverqueen.pro loads Sophia with a one-time
// `#sophia_sso=<token>` fragment minted for the signed-in user. Single-use
// nonces (nonce -> expiry unix ts) burn each token so a leaked fragment
// cannot be replayed.
static SSO_NONCES: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
    std::sync::Mutex::new(None);

/// Minimal hex decode — the bridge wire format is hex-only.
fn sso_hex_nib(c: u8) -> Option<u32> {
    match c {
        b'0'..=b'9' => Some((c - b'0') as u32),
        b'a'..=b'f' => Some((c - b'a' + 10) as u32),
        b'A'..=b'F' => Some((c - b'A' + 10) as u32),
        _ => None,
    }
}

fn sso_hex_decode(s: &str) -> Result<Vec<u8>, ()> {
    if s.len() % 2 != 0 { return Err(()); }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let hi = sso_hex_nib(b[i]).ok_or(())?;
        let lo = sso_hex_nib(b[i + 1]).ok_or(())?;
        out.push((hi * 16 + lo) as u8);
    }
    Ok(out)
}

/// HMAC-SHA256 built on the sha2 crate (no extra dependency for the bridge).
fn sso_hmac_sha256(key: &[u8], msg: &[u8]) -> Vec<u8> {
    use sha2::Digest;
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let d = sha2::Sha256::digest(key);
        k[..32].copy_from_slice(&d);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = k[i] ^ 0x36;
        opad[i] = k[i] ^ 0x5c;
    }
    let mut h1 = sha2::Sha256::new();
    h1.update(ipad);
    h1.update(msg);
    let inner = h1.finalize();
    let mut h2 = sha2::Sha256::new();
    h2.update(opad);
    h2.update(inner);
    h2.finalize().to_vec()
}

/// Constant-time equality (both sides are secrets).
fn sso_ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() { return false; }
    let mut d = 0u8;
    for (x, y) in a.iter().zip(b.iter()) { d |= x ^ y; }
    d == 0
}

fn reg_throttled(ip: std::net::IpAddr) -> bool {
    let g = REG_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else { return false };
    m.get(&ip)
        .map(|(n, at)| at.elapsed() < REG_WINDOW && *n >= REG_MAX)
        .unwrap_or(false)
}

fn reg_note(ip: std::net::IpAddr) {
    let mut g = REG_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    let ent = m.entry(ip).or_insert((0, std::time::Instant::now()));
    if ent.1.elapsed() >= REG_WINDOW {
        ent.1 = std::time::Instant::now();
        ent.0 = 0;
    }
    ent.0 += 1;
}

// ── media analysis: photos pass through, video/audio become model-readable ──
fn b64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len() / 3 * 4 + 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(T[(n >> 6) as usize & 63] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(T[n as usize & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn data_uri(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", b64_encode(bytes))
}

async fn cmd_out(secs: u64, mut cmd: tokio::process::Command) -> Option<std::process::Output> {
    match tokio::time::timeout(std::time::Duration::from_secs(secs), cmd.output()).await {
        Ok(Ok(o)) => Some(o),
        _ => None,
    }
}

fn pct_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// POST /v1/media?name=&type= — raw body. Images come back as data URIs;
/// videos yield keyframes plus a transcript of their audio track; audio-only
/// files yield a transcript. Whisper runs on CPU by default (the GPU belongs
/// to the inference engine); both tools are overridable via env.
async fn media_process(uri: &hyper::Uri, body: Incoming) -> Response<Chan> {
    use http_body_util::BodyExt;
    let qs = uri.query().unwrap_or("");
    let qget = |k: &str| -> String {
        qs.split('&')
            .filter_map(|p| p.split_once('='))
            .find(|(a, _)| *a == k)
            .map(|(_, v)| pct_decode(v))
            .unwrap_or_default()
    };
    let bytes = body.collect().await.ok().map(|b| b.to_bytes()).unwrap_or_default();
    if bytes.is_empty() {
        return with_status(json!({"error": "empty body"}), 400);
    }
    let mtype = qget("type");
    let name = qget("name");
    let dir = std::env::temp_dir().join(format!(
        "sophia-media-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    if std::fs::create_dir_all(&dir).is_err() {
        return with_status(json!({"error": "temp dir failed"}), 500);
    }
    let fname = std::path::Path::new(&name)
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media.bin".into());
    let src = dir.join(fname);
    let _ = std::fs::write(&src, &bytes);

    #[allow(unused_assignments)] // "unknown" is the fallback for unmapped mtypes
    let mut kind = "unknown".to_string();
    let mut frames: Vec<String> = Vec::new();
    let mut transcript: Option<String> = None;
    let mut duration = 0.0f64;

    if mtype.starts_with("image/") {
        kind = "image".into();
        frames.push(data_uri(&mtype, &bytes));
    } else if mtype.starts_with("video/") || mtype.starts_with("audio/") {
        kind = if mtype.starts_with("video/") { "video" } else { "audio" }.into();
        // duration
        let mut probe = tokio::process::Command::new("ffprobe");
        probe.args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]);
        probe.arg(&src);
        if let Some(o) = cmd_out(10, probe).await {
            duration = String::from_utf8_lossy(&o.stdout).trim().parse().unwrap_or(0.0);
        }
        // keyframes for video
        if kind == "video" && duration > 0.0 {
            let n = (duration / 2.0).clamp(1.0, 6.0) as usize;
            let fps = n as f64 / duration;
            let mut kf = tokio::process::Command::new("ffmpeg");
            kf.args(["-y", "-loglevel", "error", "-i"]);
            kf.arg(&src);
            kf.args(["-vf", &format!("fps={fps:.3}"), "-frames:v", &n.to_string()]);
            kf.arg(dir.join("f%02d.jpg"));
            if cmd_out(60, kf).await.is_some() {
                if let Ok(rd) = std::fs::read_dir(&dir) {
                    let mut jpgs: Vec<_> = rd.filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| p.extension().map(|x| x == "jpg").unwrap_or(false))
                        .collect();
                    jpgs.sort();
                    for p in jpgs {
                        if let Ok(b) = std::fs::read(&p) {
                            frames.push(data_uri("image/jpeg", &b));
                        }
                    }
                }
            }
        }
        // audio track (video) or the file itself (audio) → whisper on CPU
        let wav = dir.join("a.wav");
        let mut wavc = tokio::process::Command::new("ffmpeg");
        wavc.args(["-y", "-loglevel", "error", "-i"]);
        wavc.arg(&src);
        wavc.args(["-ac", "1", "-ar", "16000"]);
        wavc.arg(&wav);
        if cmd_out(60, wavc).await.is_some() {
            // CPU by default — the GPU belongs to the model engine;
            // SOPHIA_WHISPER_DEVICE overrides.
            let device = std::env::var("SOPHIA_WHISPER_DEVICE").unwrap_or_else(|_| "cpu".into());
            let wh = sophia_stt::resolve().map(|plan| {
                let args = sophia_stt::argv(&plan, &wav, &dir, None, Some(device.as_str()));
                let mut c = tokio::process::Command::new(&plan.bin);
                c.args(&args);
                c
            });
            if let Some(c) = wh {
                if cmd_out(240, c).await.is_some() {
                    let txt = dir.join("a.txt");
                    if let Ok(t) = std::fs::read_to_string(&txt) {
                        let t = t.trim().to_string();
                        if !t.is_empty() {
                            transcript = Some(t);
                        }
                    }
                } else {
                    eprintln!("[attach] transcription failed");
                }
            } else {
                eprintln!("[attach] no speech-to-text backend — run ./run.sh voice");
            }
        }
    } else if mtype == "application/pdf" || name.to_lowercase().ends_with(".pdf") {
        // Majors-style server-side parse: pdftotext turns the document into
        // plain text the model reads directly — no client-side parsing, no
        // shell. Failure here is non-fatal; the caller still has its copy.
        kind = "pdf".into();
        let mut pt = tokio::process::Command::new("pdftotext");
        pt.args(["-q", "-layout", "-enc", "UTF-8"]);
        pt.arg(&src);
        pt.arg("-");
        if let Some(o) = cmd_out(120, pt).await {
            let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !t.is_empty() { transcript = Some(t); }
        } else {
            eprintln!("[attach] pdftotext failed or is not installed");
        }
    } else {
        let _ = std::fs::remove_dir_all(&dir);
        return with_status(json!({"error": "unsupported media type: "}), 415);
    }
    let _ = std::fs::remove_dir_all(&dir);
    json_res(json!({
        "kind": kind,
        "frames": frames,
        "transcript": transcript,
        "meta": {"name": name, "type": mtype, "duration": duration, "bytes": bytes.len()},
    }))
}
// (peer ip, user) -> (fail count, window start). A few failures inside the
// window lock that pair out; successful logins clear the counter.
static LOGIN_FAILS: std::sync::Mutex<Option<std::collections::HashMap<(std::net::IpAddr, String), (u32, std::time::Instant)>>> =
    std::sync::Mutex::new(None);

const LOGIN_WINDOW: std::time::Duration = std::time::Duration::from_secs(600);
const LOGIN_MAX_FAILS: u32 = 8;

fn login_throttled(ip: std::net::IpAddr, user: &str) -> bool {
    let mut g = LOGIN_FAILS.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    m.get(&(ip, user.to_string()))
        .map(|(n, at)| at.elapsed() < LOGIN_WINDOW && *n >= LOGIN_MAX_FAILS)
        .unwrap_or(false)
}

fn login_fail(ip: std::net::IpAddr, user: &str) {
    let mut g = LOGIN_FAILS.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    let e = m.entry((ip, user.to_string())).or_insert((0, std::time::Instant::now()));
    if e.1.elapsed() >= LOGIN_WINDOW {
        e.0 = 0;
        e.1 = std::time::Instant::now();
    }
    e.0 += 1;
}

fn login_ok(ip: std::net::IpAddr, user: &str) {
    let mut g = LOGIN_FAILS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = g.as_mut() {
        m.remove(&(ip, user.to_string()));
    }
}

async fn route(req: Request<Incoming>, st: Shared) -> Response<Chan> {
    let (parts, body) = req.into_parts();
    let peerlog = parts.extensions.get::<SocketAddr>().copied();
    let path = parts.uri.path();
    let method = parts.method;
    // Temporary diagnostic: with SOPHIA_REQLOG set, every request path is
    // logged so an embedded client's traffic can be followed end to end.
    if std::env::var("SOPHIA_REQLOG").is_ok() {
        eprintln!(
            "[reqlog] {} {}?{} from={} ua={}",
            method,
            path,
            parts.uri.query().unwrap_or(""),
            peerlog.map(|a| a.ip().to_string()).unwrap_or_else(|| "?".into()),
            parts
                .headers
                .get("user-agent")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("-")
        );
    }

    // Camera-gate beacon from the embedded UI: log what the frame saw
    // (error name, featurePolicy verdict, ancestor chain, URL) so
    // permission refusals can be diagnosed from the server log alone.
    if method == Method::GET && path == "/v1/debug/camgate" {
        let q = parts.uri.query().unwrap_or("");
        eprintln!("[camgate-get] {} ua={}", q, parts.headers.get(header::USER_AGENT).and_then(|v| v.to_str().ok()).unwrap_or("-"));
        return json_res(json!({"ok": true}));
    }
    if method == Method::POST && path == "/v1/debug/camgate" {
        let b = read_json(body).await;
        eprintln!(
            "[camgate] {}",
            b.map(|v| v.to_string()).unwrap_or_else(|| "<unparsable>".into())
        );
        return json_res(json!({"ok": true}));
    }

    // ── external gate ───────────────────────────────────────────────────────
    // Requests that did not originate on this machine (loopback peer AND
    // loopback Host header) must come from a configured public-domain page
    // (SOPHIA_PUBLIC_DOMAINS — Origin / Referer) or present the rotatable
    // access key (X-Sophia-Access-Key / ?access_key=) for machine callers.
    // The small public surface stays reachable for everyone.
    let peer: Option<SocketAddr> = parts.extensions.get::<SocketAddr>().copied();
    let host_hdr = parts.headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    let local = peer.map(|p| p.ip().is_loopback()).unwrap_or(false) && host_header_is_loopback(host_hdr);
    // Same-network trust: peers on a private network (the owner's other
    // machines) are our own — no origin/access-key wall between them. Two
    // surfaces stay gated regardless: the proxy port (SOPHIA_GATED_PORTS,
    // default 2020) and anything hosted under a configured public domain —
    // the public surface keeps its login/access-key wall even for LAN peers.
    // (Strip the port from Host before the domain check: a "host:port"
    // must not slip past the suffix match.)
    let host_name = host_hdr.split(':').next().unwrap_or("");
    let lan_ok = peer.map(|p| private_ip(p.ip())).unwrap_or(false)
        && !auth::host_under_public_domains(host_name)
        && !gated_port(st.port);
    // Client opt-out of the ambient local/LAN admin identity ("sign out of
    // local admin"): with the header, this request is treated as anonymous.
    let no_local = parts
        .headers
        .get("x-sophia-no-local")
        .and_then(|v| v.to_str().ok())
        .map(|v| v == "1")
        .unwrap_or(false);
    // Machine-to-machine caller (a partner surface's enhance button and the like): a
    // valid service key IS caller identity — it passes the external gate and
    // the live login gate without a session; the route it names resolves the
    // owner from the key itself.
    let svc_ok = {
        let want = std::env::var("SOPHIA_SERVICE_KEY").unwrap_or_default();
        !want.trim().is_empty()
            && parts.headers.get("x-sophia-service-key")
                .and_then(|v| v.to_str().ok())
                .map(|v| v == want.trim())
                .unwrap_or(false)
    };
    let access_ok = auth::access_key_ok(&parts.headers, &parts.uri);
    // A registered session passes the external gate regardless of origin: the
    // origin/key check exists to stop anonymous external callers, not logged-in
    // users reaching us from a LAN address, a Referer-stripping privacy browser
    // or an embedded webview. Anonymous callers still need origin OR access key.
    let has_session = auth::token_from_headers(&parts.headers)
        .or_else(|| auth::token_from_query(&parts.uri))
        .and_then(|t| st.auth.verify(&t))
        .is_some();
    // API-key caller (Authorization: Bearer sk-sophia-… / X-Sophia-Api-Key /
    // ?api_key=) — passes the external gate, gets a model-only identity, and
    // has every completion metered against the key. Master switch:
    // METERING=true in .env (keys + metering off otherwise).
    let api_caller = if auth::current_env().metering {
        st.api_keys.identify(&parts.headers, &parts.uri)
    } else {
        None
    };
    if !local && !lan_ok && !access_ok && !svc_ok && api_caller.is_none() && !has_session && !auth::origin_allowed(&parts.headers) && !public_surface(&method, path) {
        return with_status(json!({"error": "origin not allowed"}), 403);
    }

    // ── LIVE mode gate (LIVE=true in .env): everything except the login
    // surface requires a session token (X-Sophia-Token header / ?token=). ──
    let live_env = auth::current_env();
    let live = live_env.live;
    // first-run bootstrap window: before any account exists, the /live
    // console must be reachable so the owner can be created
    let first_run = live_env.accounts.is_empty();
    let mut session: Option<auth::Session> = None;
    if live {
        let setup_path = path == "/live/status" || path == "/live/setup/owner";
        let open = path == "/health"
            || path.starts_with("/v1/auth/")
            // the console page itself is always served — it is password-gated
            // inside (login form); everything behind it stays gated
            || (method == Method::GET && path == "/live")
            // registration page: always reachable; the invite code is the gate
            || (method == Method::GET && path == "/register")
            // users admin page: served always; it gates itself on the session
            // and every API it calls is admin-only server-side
            || (method == Method::GET && path == "/users")
            || (setup_path && first_run)
            || (method == Method::GET && (path == "/" || path.starts_with("/assets/") || path.starts_with("/c/")))
            // capability preview URLs (/p/<cap>/…): the unguessable, short-lived
            // cap is the credential — sandboxd validates it, no session needed
            || (method == Method::GET && path.starts_with("/p/"));
        if !open {
            let token = auth::token_from_headers(&parts.headers)
                .or_else(|| auth::token_from_query(&parts.uri));
            match token.as_deref().and_then(|t| st.auth.verify(&t)) {
                Some(sess) => session = Some(sess),
                // API-key holder: model-only identity, metered per completion.
                // Checked BEFORE the ambient-trust arms: an explicit credential
                // defines the identity even from loopback/LAN (a presented key
                // must not silently become the local superadmin).
                None if api_caller.is_some() => session = Some(auth::Session {
                    user: format!("api:{}", api_caller.as_ref().map(|a| a.name.as_str()).unwrap_or("")),
                    admin: false,
                    expires: u64::MAX,
                    api: true,
                }),
                // Loopback + same-network trust: this machine's own requests
                // and the owner's other machines (peer AND Host both
                // non-public — see lan_ok) get the local superadmin identity
                // — the same token-less path sandboxd serves for the :8003
                // UI. Remote callers keep the login gate below.
                None if (local || lan_ok) && !no_local => session = Some(auth::Session {
                    user: "local".into(),
                    admin: true,
                    expires: u64::MAX,
                    api: false,
                }),
                // machine caller presenting the access key: allowed without a
                // session (drive/sandbox APIs still require a real session —
                // see the sandboxd guard below)
                None if access_ok => {}
                // machine caller presenting the service key: no session, but
                // the route it names resolves the owner from the key itself
                None if svc_ok => {}
                None => return with_status(json!({"error": "login required", "live": true}), 401),
            }
        }
        // /live is admin-only once any account exists
        if setup_path && !first_run && session.as_ref().map(|s| s.admin) != Some(true) {
            return with_status(json!({"error": "admin only"}), 403);
        }
    }

    // Loopback + same-network trust: a request that arrived on this machine
    // or from the owner's network with no session gets the local superadmin
    // identity — the same token-less path sandboxd already serves for the
    // local :8003 UI (directory-backed drives, no LOCAL_KEY prompt). The
    // gated proxy port and configured public-domain hosts never reach this
    // (see lan_ok above).
    if live && (local || lan_ok) && !no_local && session.is_none() {
        session = Some(auth::Session {
            user: "local".into(),
            admin: true,
            expires: u64::MAX,
            api: false,
        });
    }

    // API keys are model-only: the OpenAI surface plus their own meter.
    // Drives, the agent, the browser pane and the terminal stay with
    // logged-in humans.
    if session.as_ref().map(|s| s.api).unwrap_or(false) {
        let allowed = path == "/health"
            || path.starts_with("/v1/auth/")
            || path == "/v1/models"
            || path == "/v1/chat/completions"
            || path == "/v1/usage";
        if !allowed {
            return with_status(json!({"error": "this API key is model-only (chat, models, usage)"}), 403);
        }
    }

    // The caller's raw session token — forwarded to sandboxd on the user's
    // behalf (sandboxd re-validates it against this harness).
    let caller_token = auth::token_from_headers(&parts.headers)
        .or_else(|| auth::token_from_query(&parts.uri));

    // Host-side surfaces are admin-only in LIVE mode: the browser pane drives
    // a Chromium on the hosting machine, so non-admin users must not reach it.
    if live
        && path.starts_with("/v1/browser/")
        && !session.as_ref().map(|s| s.admin).unwrap_or(false)
    {
        return with_status(json!({"error": "the browser runs on the host and is admin-only"}), 403);
    }

    // ── sandboxd gateway ────────────────────────────────────────────────────
    // The drive/filesystem and sandbox APIs live in tools/sandboxd.py on a
    // local port. A page served over HTTPS cannot reach that localhost port
    // (mixed content + wrong host), so proxy them through this server: the
    // browser only ever talks to the harness (same origin), and the harness
    // forwards to sandboxd over loopback. Auth is still enforced — the LIVE
    // gate above already required a session, and sandboxd re-validates the
    // forwarded X-Sophia-Token against /v1/auth/verify.
    if is_sandboxd_path(path) {
        // Drive/sandbox APIs act as the logged-in user (tenant identity), so
        // they require a real session even when the access key unlocked the
        // harness — the key alone would land on sandboxd's token-less local
        // superadmin path. Capability URLs (/p/) are the exception: the cap
        // itself is the credential.
        if live && session.is_none() && !path.starts_with("/p/") {
            return with_status(json!({"error": "login required for drive and sandbox APIs"}), 401);
        }
        let target = parts
            .uri
            .path_and_query()
            .map(|p| p.as_str().to_string())
            .unwrap_or_default();
        let mut hdrs: Vec<(&str, String)> = Vec::new();
        for name in ["x-sophia-token", "x-sophia-tenant", "x-sophia-local-key", "authorization", "content-type"] {
            if let Some(v) = parts.headers.get(name).and_then(|v| v.to_str().ok()) {
                hdrs.push((name, v.to_string()));
            }
        }
        return proxy_sandboxd(method, target, hdrs, body).await;
    }

    // ── voice: speech synthesis ─────────────────────────────────────────────
    // Words in, audio out: the web UI sends the summary of a reply and gets
    // it spoken back. NeuTTS Mini 1 lives in tools/voice on a loopback port;
    // this hop keeps it same-origin for the page and behind the live-mode gate.
    if method == Method::POST && path == "/v1/speech" {
        if (live && session.is_none()) {
            return with_status(json!({"error": "login required for speech"}), 401);
        }
        use http_body_util::BodyExt;
        let payload = body.collect().await.ok().map(|b| b.to_bytes()).unwrap_or_default();
        // The call path cleans what it speaks; clean here too so dictation
        // and reply speech never read markers or stage directions aloud.
        let payload = match serde_json::from_slice::<Value>(&payload) {
            Ok(Value::Object(mut m)) => match m.get("text").and_then(Value::as_str).map(str::to_string) {
                Some(t) => {
                    m.insert("text".into(), Value::String(voice::clean_spoken(&t)));
                    Bytes::from(serde_json::to_vec(&Value::Object(m)).unwrap_or_default())
                }
                None => payload,
            },
            _ => payload,
        };
        return match reqwest_client()
            .post("http://127.0.0.1:8199/synthesize")
            .header(header::CONTENT_TYPE, "application/json")
            .body(payload)
            .send()
            .await
        {
            Ok(up) => {
                let status = up.status().as_u16();
                let bytes = up.bytes().await.unwrap_or_default();
                let mut builder = Response::builder().status(status);
                builder = builder.header(header::CONTENT_TYPE, "audio/wav");
                builder
                    .header(header::CONTENT_LENGTH, bytes.len())
                    .body(body::from_bytes(bytes))
                    .expect("speech response")
            }
            Err(_) => with_status(json!({"error": "speech service unreachable"}), 502),
        }
    }

    // ── member: the signed-in member's own profile ────────────────────────
    // The greeting surface needs a name for the member in front of it, and
    // the whitelisted snapshot already carries one (plus the join date).
    // Same key, same uuid, same scoping as member_stats: never anyone else.
    if method == Method::GET && path == "/v1/member/me" {
        let Some(sess) = session.as_ref() else {
            return with_status(json!({"error": "login required"}), 401);
        };
        let Some(uuid) = agent::uuid_from_username(&sess.user) else {
            return json_res(json!({"member": false}));
        };
        let Some(key) = agent::stats_key() else {
            return json_res(json!({"member": false}));
        };
        let Some(stats_base) = agent::stats_base() else {
            return json_res(json!({"member": false}));
        };
        let fetched = reqwest::Client::new()
            .get(format!("{stats_base}/user/{uuid}"))
            .header("X-Sophia-Stats-Key", key)
            .send()
            .await;
        return match fetched {
            Ok(r) if r.status().is_success() => {
                let v: Value = r.json().await.unwrap_or(Value::Null);
                // The service wraps its payload in {"success":..,"data":{..}};
                // older shapes put profile at the top level — accept both.
                let v = v.get("data").unwrap_or(&v);
                let p = v.get("profile").unwrap_or(&Value::Null);
                let name = p
                    .get("display_name")
                    .and_then(Value::as_str)
                    .or_else(|| p.get("handle").and_then(Value::as_str))
                    .unwrap_or("");
                json_res(json!({
                    "member": true,
                    "name": name,
                    "joined_at": p.get("joined_at").and_then(Value::as_str).unwrap_or(""),
                }))
            }
            _ => json_res(json!({"member": false})),
        };
    }

    // ── auth surface (never gated) ─────────────────────────────────────────
    if method == Method::POST && path == "/v1/auth/login" {
        // Brute-force throttle: a few failures per (peer, user) per window —
        // the public face of the service must not be a password oracle.
        let login_ip = parts
            .extensions
            .get::<SocketAddr>()
            .map(|a| a.ip())
            .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let user = b.get("user").and_then(Value::as_str).unwrap_or("");
        let user = user.to_string();
        if login_throttled(login_ip, &user) {
            return with_status(json!({"error": "too many failed logins — wait and try again"}), 429);
        }
        let pass = b.get("password").and_then(Value::as_str).unwrap_or("");
        // 2FA resolution: the user's own enrolled secret wins; otherwise the
        // global (admin) secret applies to admin accounts only. Two-step
        // flow: the password is verified first, and only accounts that
        // actually require a code get the "2fa-required" challenge (the UI
        // then reveals the code field). Accounts without 2FA get a session
        // immediately — the field never shows for them.
        let env = auth::current_env();
        let is_admin = env.admins.iter().any(|a| a == &user);
        let secret = st.auth.user_totp_secret(&user).or_else(|| {
            if is_admin && !env.totp_secret.is_empty() { Some(env.totp_secret.clone()) } else { None }
        });
        if !st.auth.check(&user, pass) {
            login_fail(login_ip, &user);
            return with_status(json!({"error": "invalid user or password"}), 401);
        }
        if let Some(sec) = secret {
            let code = b.get("code").and_then(Value::as_str).unwrap_or("").trim();
            if code.is_empty() {
                return json_res(json!({"status": "2fa-required", "message": "password ok — enter your 2FA code"}));
            }
            if !auth::totp_verify(&sec, code) {
                login_fail(login_ip, &user);
                return with_status(json!({"error": "invalid 2FA code"}), 401);
            }
        }
        return match st.auth.login(&user, pass) {
            Some((token, sess)) => {
                login_ok(login_ip, &user);
                json_res(json!({"token": token, "user": sess.user, "admin": sess.admin, "live": true}))
            }
            None => {
                login_fail(login_ip, &user);
                with_status(json!({"error": "invalid user or password"}), 401)
            }
        };
    }
    // silverqueen.pro SSO bridge: the /home embed loads Sophia with a
    // one-time `#sophia_sso=<token>` fragment minted for its signed-in
    // user. Wire format: hex(username:exp:nonce) + "." + hex(hmac-sha256
    // keyed with SOPHIA_SSO_SECRET). Single-use — the nonce burns on first
    // sight. Existing Sophia accounts keep their privileges; unknown
    // usernames are created on first use with a random password nobody
    // types, the same policy as the wallet handoff.
    if method == Method::POST && path == "/v1/auth/sq-sso" {
        let secret = auth::current_env().sso_secret;
        if secret.trim().is_empty() {
            return with_status(json!({"error": "sso bridge not configured"}), 501);
        }
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let token = b.get("token").and_then(Value::as_str).unwrap_or("").trim().to_string();
        let Some((ph, sh)) = token.split_once('.') else {
            return with_status(json!({"error": "invalid token"}), 401);
        };
        let (Ok(payload), Ok(sig)) = (sso_hex_decode(ph), sso_hex_decode(sh)) else {
            return with_status(json!({"error": "invalid token"}), 401);
        };
        let expect = sso_hmac_sha256(secret.as_bytes(), &payload);
        if !sso_ct_eq(&sig, &expect) {
            return with_status(json!({"error": "invalid token"}), 401);
        }
        let payload_str = String::from_utf8_lossy(&payload).into_owned();
        let mut it = payload_str.split(':');
        let user = it.next().unwrap_or("");
        let exp: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let nonce = it.next().unwrap_or("");
        if user.is_empty() || exp == 0 || nonce.is_empty() || it.next().is_some() {
            return with_status(json!({"error": "invalid token"}), 401);
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs()).unwrap_or(0);
        if exp <= now {
            return with_status(json!({"error": "token expired"}), 401);
        }
        {
            let mut seen = SSO_NONCES.lock().expect("sso nonce lock");
            let map = seen.get_or_insert_with(std::collections::HashMap::new);
            map.retain(|_, at| *at > now);
            if map.contains_key(nonce) {
                return with_status(json!({"error": "token already used"}), 401);
            }
            map.insert(nonce.to_string(), exp);
        }
        let user = user.to_string();
        if !auth::current_env().accounts.iter().any(|(u, _, _)| *u == user) {
            let Some(pass) = auth::random_hex(32) else {
                return with_status(json!({"error": "server error"}), 500);
            };
            if let Err(e) = auth::create_account(&user, &pass, false) {
                // A concurrent first use may have created it a moment ago.
                if !auth::current_env().accounts.iter().any(|(u, _, _)| *u == user) {
                    return with_status(json!({"error": format!("cannot create account: {e}")}), 500);
                }
            }
        }
        return match st.auth.issue_for(&user) {
            Some((tok, sess)) => json_res(json!({
                "ok": true,
                "token": tok,
                "user": sess.user,
                "admin": sess.admin,
                "live": true,
                "embedded": true,
            })),
            None => with_status(json!({"error": "cannot open a session for this account"}), 500),
        };
    }
    // Wallet embed handoff: a one-time `gmt_music_` token minted by the
    // member's signed-in wallet-platform session, carried in the framed Sophia's URL
    // hash. Prove it against the wallet platform — single-use, 10-minute TTL, issuer-
    // pinned — and hand back a session for the member's linked Sophia
    // account, created on first use with a random password nobody ever
    // types. No login wall, no 2FA on this path: the wallet session *is* the
    // credential, and only wallet origins may open this door.
    if method == Method::POST && path == "/v1/auth/embed" {
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let token = b.get("token").and_then(Value::as_str).unwrap_or("").trim().to_string();
        let parent = b.get("parent_origin").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if !auth::embed_parent_ok(&parent) {
            return with_status(json!({"error": "this frame is not allowed to open Sophia"}), 403);
        }
        if !token.starts_with("gmt_music_") || token.len() > 100 {
            return with_status(json!({"error": "invalid handoff credential"}), 401);
        }
        // Server-side call: the browser keeps no credential beyond the
        // handoff itself, and the wallet-platform endpoint is the single-use gate.
        // Both ends are operator-configured (no defaults baked in): the
        // authorize endpoint, and — optionally — the issuer it must name.
        let Ok(base) = std::env::var("SOPHIA_WALLET_VERIFY_URL") else {
            return with_status(json!({"error": "wallet embed handoff is not configured"}), 501);
        };
        let base = base.trim().to_string();
        if base.is_empty() {
            return with_status(json!({"error": "wallet embed handoff is not configured"}), 503);
        }
        let url = format!("{}/api/v1/internal/music/authorize", base.trim_end_matches('/'));
        let want_issuer = std::env::var("SOPHIA_EMBED_ISSUER").unwrap_or_default();
        let external = tokio::time::timeout(std::time::Duration::from_secs(8), async {
            let client = reqwest::Client::builder().build().ok()?;
            let res = client.post(url.as_str()).json(&json!({"token": token})).send().await.ok()?;
            if !res.status().is_success() {
                return None;
            }
            let v: Value = res.json().await.ok()?;
            let data = v.get("data")?;
            if data.get("active").and_then(Value::as_bool) != Some(true) {
                return None;
            }
            if !want_issuer.is_empty()
                && data.get("issuer").and_then(Value::as_str).unwrap_or("") != want_issuer.as_str()
            {
                return None;
            }
            let ext = data.get("external_id").and_then(Value::as_str).unwrap_or("");
            if ext.is_empty() || ext.len() > 128 {
                return None;
            }
            Some(ext.to_string())
        })
        .await
        .ok()
        .flatten();
        let Some(external) = external else {
            return with_status(json!({"error": "invalid or inactive handoff credential"}), 401);
        };
        if std::env::var("SOPHIA_REQLOG").is_ok() {
            eprintln!("[reqlog] embed verified parent={parent} ext_len={}", external.len());
        }
        let Some(user) = auth::wallet_username(&external) else {
            return with_status(json!({"error": "invalid handoff credential"}), 401);
        };
        // First use for this member: create the linked account. The password
        // is random and kept nowhere — the account is entered through this
        // handshake or the admin console, never by typing it.
        if !auth::current_env().accounts.iter().any(|(u, _, _)| *u == user) {
            let Some(pass) = auth::random_hex(32) else {
                return with_status(json!({"error": "server error"}), 500);
            };
            if let Err(e) = auth::create_account(&user, &pass, false) {
                // A concurrent first embed may have created it a moment ago.
                if !auth::current_env().accounts.iter().any(|(u, _, _)| *u == user) {
                    return with_status(json!({"error": format!("cannot create account: {e}")}), 500);
                }
            }
        }
        return match st.auth.issue_for(&user) {
            Some((tok, sess)) => json_res(json!({
                "token": tok,
                "user": sess.user,
                "admin": sess.admin,
                "live": true,
                "embedded": true,
            })),
            None => with_status(json!({"error": "cannot open a session for this account"}), 500),
        };
    }
    if method == Method::POST && path == "/v1/auth/logout" {
        if let Some(t) = auth::token_from_headers(&parts.headers) {
            st.auth.revoke(&t);
        }
        return json_res(json!({"ok": true}));
    }
    if method == Method::GET && path == "/v1/auth/session" {
        let sess = auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t));
        let totp_required = !auth::current_env().totp_secret.is_empty();
        return match sess {
            Some(sess) => json_res(json!({"user": sess.user, "admin": sess.admin, "live": live, "totp_required": totp_required, "totp_enrolled": st.auth.has_user_totp(&sess.user) || (sess.admin && totp_required)})),
            None if api_caller.is_some() => json_res(json!({
                "user": format!("api:{}", api_caller.as_ref().map(|a| a.name.as_str()).unwrap_or("")),
                "admin": false, "live": live, "api": true,
                "totp_required": false, "totp_enrolled": false,
            })),
            None if live && (local || lan_ok) && !no_local => json_res(json!({"user": "local", "admin": true, "live": live, "totp_required": false, "totp_enrolled": false})),
            None if live => with_status(json!({"error": "login required", "live": true, "totp_required": totp_required}), 401),
            None => json_res(json!({"user": Value::Null, "admin": false, "live": false, "totp_required": false})),
        };
    }
    // Identity switching for owner-linked accounts (see auth::links_path):
    // the signed-in session may swap into linked identities without a password;
    // a linked account missing from the store is created on first use (its
    // admin-ness then follows ADMINS, never the switch itself).
    if method == Method::GET && path == "/v1/auth/identities" {
        let cur = auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t));
        let Some(sess) = cur else { return with_status(json!({"error": "no session"}), 401) };
        let ids = auth::linked_users(&sess.user);
        let list: Vec<Value> = ids.iter().map(|u| json!({
            "id": u,
            "label": auth::user_label(u).unwrap_or_else(|| u.clone()),
        })).collect();
        return json_res(json!({
            "user": sess.user,
            "label": auth::user_label(&sess.user).unwrap_or_default(),
            "admin": sess.admin,
            "identities": list,
        }));
    }
    if method == Method::POST && path == "/v1/auth/switch" {
        let cur = auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t));
        let Some(sess) = cur else { return with_status(json!({"error": "no session"}), 401) };
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let want = b.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if want.is_empty() || !auth::linked_users(&sess.user).iter().any(|u| u == &want) {
            return with_status(json!({"error": "not a linked identity"}), 403);
        }
        let env = auth::current_env();
        if !env.accounts.iter().any(|(u, _, _)| *u == want) {
            if let Some(pass) = auth::random_hex(32) {
                let _ = auth::create_account(&want, &pass, false);
            }
        }
        eprintln!("[auth] identity switch {} -> {}", sess.user, want);
        return match st.auth.issue_for(&want) {
            Some((tok, ns)) => json_res(json!({
                "ok": true, "token": tok, "user": ns.user, "admin": ns.admin, "live": live, "embedded": true,
            })),
            None => with_status(json!({"error": "cannot open a session for that account"}), 500),
        };
    }
    if method == Method::POST && path == "/v1/auth/verify" {
        // internal: sandboxd validates a browser session token against this
        let sess = auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t));
        return match sess {
            Some(sess) => json_res(json!({"user": sess.user, "admin": sess.admin})),
            None => with_status(json!({"error": "no session"}), 401),
        };
    }
    if method == Method::POST && path == "/v1/auth/register" {
        // invite-gated self-registration (/register). Creates a plain
        // (non-admin) account and logs the new user straight in.
        let reg_ip = parts
            .extensions
            .get::<SocketAddr>()
            .map(|a| a.ip())
            .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
        if reg_throttled(reg_ip) {
            return with_status(json!({"error": "too many accounts from this address — wait and try again"}), 429);
        }
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let user = b.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
        let password = b.get("password").and_then(Value::as_str).unwrap_or("");
        let code = b.get("code").and_then(Value::as_str).unwrap_or("").trim().to_uppercase();
        // invite codes are optional while open registration is on (the admin
        // default); with it off — or when a code is supplied — it must be valid
        let open = auth::current_env().open_registration;
        if code.is_empty() && !open {
            return with_status(json!({"error": "invite code required"}), 400);
        }
        if !code.is_empty() {
            if let Err(e) = st.invites.peek(&code) {
                return with_status(json!({"error": e}), 400);
            }
        }
        // create the account (validates username/password/uniqueness)
        if let Err(e) = auth::create_account(&user, password, false) {
            return with_status(json!({"error": e}), 400);
        }
        reg_note(reg_ip);
        // consume a supplied invite; roll the account back if this fails
        if !code.is_empty() {
            if let Err(e) = st.invites.consume(&code) {
                let _ = auth::remove_account(&user);
                return with_status(json!({"error": e}), 400);
            }
        }
        // 4. auto-login
        return match st.auth.login(&user, password) {
            Some((token, sess)) => json_res(json!({"ok": true, "token": token, "user": sess.user})),
            None => with_status(json!({"error": "account created but login failed"}), 500),
        };
    }

    // ── per-user optional 2FA (self-service; needs a session even when the
    // live gate is off, so the check is explicit here) ──────────────────────
    if path.starts_with("/v1/auth/2fa/") {
        let Some(sess) = auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t)) else {
            return with_status(json!({"error": "login required"}), 401);
        };
        let user = sess.user.clone();
        if method == Method::POST && path == "/v1/auth/2fa/enroll" {
            let Some(secret) = st.auth.stage_user_totp(&user) else {
                return with_status(json!({"error": "no rng"}), 500);
            };
            let otpauth = format!(
                "otpauth://totp/sophia:{}?secret={}&issuer=sophia&algorithm=SHA1&digits=6&period=30",
                user, secret
            );
            return json_res(json!({"secret": secret, "otpauth": otpauth}));
        }
        if method == Method::POST && path == "/v1/auth/2fa/confirm" {
            let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
            let code = b.get("code").and_then(Value::as_str).unwrap_or("");
            if !st.auth.confirm_user_totp(&user, code) {
                return with_status(json!({"error": "wrong code — or no enrollment pending; start again"}), 401);
            }
            return json_res(json!({"ok": true}));
        }
        if method == Method::POST && path == "/v1/auth/2fa/disable" {
            let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
            let code = b.get("code").and_then(Value::as_str).unwrap_or("");
            if !st.auth.has_user_totp(&user) {
                return with_status(json!({"error": "2FA is not enabled for this account"}), 400);
            }
            // proof of possession: a current code is required to disable
            let secret = st.auth.user_totp_secret(&user).unwrap_or_default();
            if !auth::totp_verify(&secret, code) {
                return with_status(json!({"error": "invalid 2FA code"}), 401);
            }
            st.auth.remove_user_totp(&user);
            return json_res(json!({"ok": true}));
        }
        return with_status(json!({"error": "not found"}), 404);
    }

    // ── users admin page (full-page surface) ───────────────────────────────
    if method == Method::GET && path == "/users" {
        let ui = load_users_ui();
        if ui.is_empty() {
            return with_status(json!({"error": "web/users.html not found"}), 404);
        }
        return html_resp(&parts.headers, ui);
    }

    // ── /live setup console ─────────────────────────────────────────────────
    if method == Method::GET && path == "/live" {
        let ui = load_live_ui();
        if ui.is_empty() {
            return with_status(json!({"error": "web/live.html not found"}), 404);
        }
        return html_resp(&parts.headers, ui);
    }
    if method == Method::GET && path == "/register" {
        let ui = load_register_ui();
        if ui.is_empty() {
            return with_status(json!({"error": "web/register.html not found"}), 404);
        }
        return html_resp(&parts.headers, ui);
    }
    if method == Method::GET && path == "/live/status" {
        let env = auth::current_env();
        let db_configured = !env.database_url.is_empty();
        let db_reachable = if db_configured { auth::db_reachable().unwrap_or(false) } else { false };
        return json_res(json!({
            "live": env.live,
            "accounts": env.accounts.len(),
            "totp_enrolled": !env.totp_secret.is_empty(),
            "local_key_set": !env.local_key.is_empty(),
            "db_configured": !env.database_url.is_empty(),
            "db_reachable": db_reachable,
        }));
    }
    if method == Method::POST && path == "/live/setup/owner" {
        // first-run only: the moment any account exists this door is shut
        let env = auth::current_env();
        if !env.accounts.is_empty() {
            return with_status(json!({"error": "setup already complete — log in instead"}), 403);
        }
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let user = b.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
        let password = b.get("password").and_then(Value::as_str).unwrap_or("");
        return match auth::create_account(&user, password, true) {
            Err(e) => with_status(json!({"error": e}), 400),
            Ok(()) => match st.auth.login(&user, password) {
                Some((token, sess)) => json_res(json!({
                    "ok": true, "token": token, "user": sess.user, "admin": true,
                    "next": "enroll 2FA now — Settings → 2FA",
                })),
                None => with_status(json!({"error": "account created but login failed"}), 500),
            },
        }
    }

    // ── admin settings (session required even when LIVE is off, so the
    // /live console can flip live mode in both directions) ──────────────────
    if path.starts_with("/v1/admin/") {
        let admin_sess = session.or_else(|| {
            auth::token_from_headers(&parts.headers).and_then(|t| st.auth.verify(&t))
        });
        let Some(sess) = admin_sess else {
            return with_status(json!({"error": "login required"}), 401);
        };
        if !sess.admin {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let admin_body: Value = if method == Method::POST {
            read_json(body).await.unwrap_or_else(|| json!({}))
        } else {
            json!({})
        };
        let env = auth::current_env();
        // 2FA enforcement: once the console exists, every state-changing
        // admin operation requires an enrolled authenticator (the enroll +
        // confirm pair are exempt — that IS the enrollment flow). Escape
        // hatch: clear ADMIN_TOTP_SECRET in .env by hand.
        let totp_enrolled = !env.totp_secret.is_empty();
        let privileged = path != "/v1/admin/totp/enroll" && path != "/v1/admin/totp/confirm";
        if method == Method::POST && totp_enrolled == false && privileged {
            return with_status(json!({"error": "enroll 2FA first (console → 2FA)", "code": "totp-required"}), 403);
        }
        if method == Method::GET && path == "/v1/admin/settings" {
            return json_res(json!({
                "live": env.live,
                "local_key_set": !env.local_key.is_empty(),
                "totp_enrolled": totp_enrolled,
                "login_test_ok": st.auth.login_test_ok(&sess.user),
                "open_registration": env.open_registration,
                "user": sess.user,
            }));
        }
        if method == Method::POST && path == "/v1/admin/registration" {
            let on = admin_body.get("open").and_then(Value::as_bool).unwrap_or(true);
            if auth::env_set("OPEN_REGISTRATION", if on { "true" } else { "false" }).is_err() {
                return with_status(json!({"error": "cannot write .env"}), 500);
            }
            return json_res(json!({"ok": true, "open_registration": on}));
        }
        if method == Method::GET && (path == "/v1/admin/users" || path == "/v1/admin/users/query") {
            // One endpoint, two faces: no params returns every user (the
            // shape consumers have always had); q/offset/limit page and
            // filter for the console, which must survive a million accounts.
            let q = query_param(&parts.uri, "q").unwrap_or_default();
            let legacy = path == "/v1/admin/users";
            let limit = query_param(&parts.uri, "limit")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(if legacy { usize::MAX } else { 50 })
                .clamp(1, if legacy { usize::MAX } else { 500 });
            let offset = query_param(&parts.uri, "offset").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            return json_res(admin_users_page(&env, &st, q.trim(), offset, limit).await);
        }
        if method == Method::GET && path == "/v1/admin/users/usage" {
            let user = query_param(&parts.uri, "user").unwrap_or_default();
            return json_res(json!({"usage": st.api_keys.recent_usage(&user, 50)}));
        }
        // Generation credits: the manual per-user daily caps behind the
        // media tools (drive/image-quota.json "limits"). GET shows the whole
        // quota book; POST grants/revokes one user's entry.
        if method == Method::GET && path == "/v1/admin/quota" {
            let mut d = agent::quota_dump();
            if let Some(o) = d.as_object_mut() {
                o.insert("today".to_string(), json!(agent::quota_today()));
            }
            return json_res(d);
        }
        if method == Method::POST && path == "/v1/admin/quota" {
            let user = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if user.is_empty() {
                return with_status(json!({"error": "user required"}), 400);
            }
            if admin_body.get("clear").and_then(Value::as_bool).unwrap_or(false) {
                return match agent::quota_grant(&user, None) {
                    Ok(()) => json_res(json!({"ok": true, "user": user, "cleared": true})),
                    Err(e) => with_status(json!({"error": e}), 400),
                };
            }
            let mut entry = json!({});
            let mut has = false;
            if let Some(u) = admin_body.get("units").and_then(Value::as_u64) {
                entry["units"] = json!(u.min(1_000_000));
                has = true;
            }
            if let Some(v) = admin_body.get("video").and_then(Value::as_bool) {
                entry["video"] = json!(v);
                has = true;
            }
            if let Some(d) = admin_body.get("days").and_then(Value::as_u64) {
                // "until" is an epoch day past which the grant reads as absent
                entry["until"] = json!(agent::quota_today().saturating_add(d.min(3650)));
                has = true;
            }
            if !has {
                return with_status(json!({"error": "units, video, days, or clear required"}), 400);
            }
            let shown = entry.clone();
            return match agent::quota_grant(&user, Some(entry)) {
                Ok(()) => json_res(json!({"ok": true, "user": user, "entry": shown})),
                Err(e) => with_status(json!({"error": e}), 400),
            };
        }
        // Global rate card: what a credit costs, what each medium costs, and
        // the default daily cap. GET shows it; POST patches it (atomic, clamped,
        // effective for every later generation — no restart).
        if method == Method::GET && path == "/v1/admin/rates" {
            return json_res(agent::rates_dump());
        }
        if method == Method::POST && path == "/v1/admin/rates" {
            return match agent::rates_set(&admin_body) {
                Ok(()) => json_res(json!({"ok": true, "rates": agent::rates_dump()})),
                Err(e) => with_status(json!({"error": e}), 400),
            };
        }
        // Credit balances: persistent per-user balances in fractional credits.
        // GET shows the book; POST adds, sets, or clears one user's balance.
        if method == Method::GET && path == "/v1/admin/credits" {
            return json_res(json!({"balances": agent::balances_dump(), "rates": agent::rates_dump()}));
        }
        // Storage growth monitor: per-user ledger (billed GB, debt, wipes,
        // 30-day byte samples) for enterprise capacity planning.
        if method == Method::GET && path == "/v1/admin/storage" {
            return json_res(crate::storage::dump());
        }
        if method == Method::POST && path == "/v1/admin/credits" {
            let user = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if user.is_empty() {
                return with_status(json!({"error": "user required"}), 400);
            }
            if admin_body.get("clear").and_then(Value::as_bool).unwrap_or(false) {
                return match agent::balance_clear(&user) {
                    Ok(()) => json_res(json!({"ok": true, "user": user, "cleared": true})),
                    Err(e) => with_status(json!({"error": e}), 400),
                };
            }
            let res = if let Some(set) = admin_body.get("set").and_then(Value::as_f64) {
                agent::balance_set(&user, set)
            } else {
                match admin_body.get("amount").and_then(Value::as_f64) {
                    Some(a) => agent::balance_grant(&user, a),
                    None => return with_status(json!({"error": "amount, set, or clear required"}), 400),
                }
            };
            return match res {
                Ok(()) => json_res(json!({"ok": true, "user": user, "balance": agent::balance(&user)})),
                Err(e) => with_status(json!({"error": e}), 400),
            };
        }
        if method == Method::POST && path == "/v1/admin/users" {
            let user = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let password = admin_body.get("password").and_then(Value::as_str).unwrap_or("");
            let make_admin = admin_body.get("admin").and_then(Value::as_bool).unwrap_or(false);
            return match auth::create_account(&user, password, make_admin) {
                Err(e) => with_status(json!({"error": e}), 400),
                Ok(()) => json_res(json!({"ok": true, "user": user, "admin": make_admin})),
            };
        }
        if method == Method::POST && path == "/v1/admin/users/remove" {
            let user = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if user == sess.user {
                return with_status(json!({"error": "you cannot remove your own account"}), 400);
            }
            if env.admins.iter().filter(|a| **a == user).count() == 1 && env.admins.len() <= 1 {
                return with_status(json!({"error": "cannot remove the last admin"}), 400);
            }
            // Key-only holders (no login account): there is nothing to delete
            // from accounts — cut their keys instead, so "remove" always means
            // "this person can no longer reach the service".
            if !env.accounts.iter().any(|(u, _, _)| *u == user) {
                let keys = st.api_keys.purge_user(&user);
                return json_res(json!({"ok": true, "removed": user, "keys_revoked": keys, "note": "no account existed; keys removed"}));
            }
            return match auth::remove_account(&user) {
                Err(e) => with_status(json!({"error": e}), 400),
                Ok(()) => {
                    let keys = st.api_keys.purge_user(&user);
                    json_res(json!({"ok": true, "removed": user, "keys_revoked": keys}))
                }
            };
        }
        if method == Method::POST && path == "/v1/admin/login-test" {
            // the pre-flight for flipping live mode: prove the credentials
            // (password + 2FA code) actually work before they are required
            let user = {
                let u = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim();
                if u.is_empty() { sess.user.clone() } else { u.to_string() }
            };
            let password = admin_body.get("password").and_then(Value::as_str).unwrap_or("");
            if !env.totp_secret.is_empty() {
                let code = admin_body.get("code").and_then(Value::as_str).unwrap_or("");
                if !auth::totp_verify(&env.totp_secret, code) {
                    return with_status(json!({"error": "invalid or missing 2FA code"}), 401);
                }
            }
            if !st.auth.check(&user, password) {
                return with_status(json!({"error": "login test failed: bad credentials"}), 401);
            }
            st.auth.mark_login_test(&user);
            return json_res(json!({"ok": true, "tested_as": user, "ttl_secs": 900}));
        }
        if method == Method::POST && path == "/v1/admin/live" {
            // enabling OR disabling requires a passed login test (15 min TTL)
            if !st.auth.login_test_ok(&sess.user) {
                return with_status(json!({
                    "error": "run the login test first (console → first-run gate)",
                    "code": "login-test-required",
                }), 403);
            }
            let on = admin_body.get("on").and_then(Value::as_bool).unwrap_or(false);
            if auth::env_set("LIVE", if on { "true" } else { "false" }).is_err() {
                return with_status(json!({"error": "cannot write .env"}), 500);
            }
            return json_res(json!({"ok": true, "live": on}));
        }
        if method == Method::POST && path == "/v1/admin/db-password" {
            // set/rotate the database role password; .env is updated only
            // after the new password verifies against the live database
            let env_now = auth::current_env();
            if !env_now.totp_secret.is_empty() {
                let code = admin_body.get("code").and_then(Value::as_str).unwrap_or("");
                if !auth::totp_verify(&env_now.totp_secret, code) {
                    return with_status(json!({"error": "2FA code required to change the database password"}), 403);
                }
            }
            let role = admin_body.get("role").and_then(Value::as_str).unwrap_or("app");
            let custom = admin_body.get("new_password").and_then(Value::as_str)
                .map(str::trim).filter(|s| !s.is_empty());
            return match auth::db_set_password(role, custom) {
                Ok(pw) => json_res(json!({
                    "ok": true, "role": role, "password": pw,
                    "env_updated": if role.contains("owner") { "SOPHIA_DB_OWNER_PASSWORD" } else { "DATABASE_URL" },
                })),
                Err(e) => with_status(json!({"error": e}), 400),
            }
        }
        if method == Method::GET && path == "/v1/admin/invites" {
            return json_res(json!({"invites": st.invites.list()}));
        }
        if method == Method::POST && path == "/v1/admin/invites" {
            let note = admin_body.get("note").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let uses = admin_body.get("uses").and_then(Value::as_u64).unwrap_or(1).clamp(1, 50) as u32;
            return match st.invites.create(&sess.user, uses, &note) {
                Some(inv) => json_res(json!({
                    "ok": true, "code": inv.code, "uses_left": inv.uses_left,
                    "url": format!("/register?code={}", inv.code),
                })),
                None => with_status(json!({"error": "could not generate a code"}), 500),
            };
        }
        if method == Method::POST && path == "/v1/admin/invites/revoke" {
            let code = admin_body.get("code").and_then(Value::as_str).unwrap_or("").trim().to_uppercase();
            return json_res(json!({"ok": st.invites.revoke(&code)}));
        }
        if method == Method::POST && path == "/v1/admin/users/2fa-reset" {
            let user = admin_body.get("user").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let had = st.auth.remove_user_totp(&user);
            return json_res(json!({"ok": true, "user": user, "had_2fa": had}));
        }
        if method == Method::POST && path == "/v1/admin/totp/enroll" {
            // 2FA belongs to a real account: the ambient local/LAN identity
            // has no password and nothing to bind a secret to — enrolling
            // from it would create an authenticator entry login never uses.
            if !env.accounts.iter().any(|(u, _, _)| *u == sess.user) {
                return with_status(
                    json!({"error": "log in as an account first — the ambient local identity cannot enroll 2FA"}),
                    400,
                );
            }
            let Some(bytes) = auth::random_bytes(20) else {
                return with_status(json!({"error": "no rng"}), 500);
            };
            let secret = auth::base32_encode(&bytes);
            st.auth.set_pending_totp(Some(secret.clone()));
            let otpauth = format!(
                "otpauth://totp/sophia:{}?secret={}&issuer=sophia&algorithm=SHA1&digits=6&period=30",
                sess.user, secret
            );
            return json_res(json!({"secret": secret, "otpauth": otpauth}));
        }
        if method == Method::POST && path == "/v1/admin/totp/confirm" {
            let code = admin_body.get("code").and_then(Value::as_str).unwrap_or("");
            let Some(pending) = st.auth.pending_totp() else {
                return with_status(json!({"error": "no enrollment in progress"}), 400);
            };
            if !auth::totp_verify(&pending, code) {
                return with_status(json!({"error": "wrong code — check the authenticator's clock"}), 401);
            }
            if auth::env_set("ADMIN_TOTP_SECRET", &pending).is_err() {
                return with_status(json!({"error": "cannot write .env"}), 500);
            }
            st.auth.set_pending_totp(None);
            return json_res(json!({"ok": true}));
        }
        if method == Method::POST && path == "/v1/admin/local-key/rotate" {
            // 2FA is mandatory once an authenticator is enrolled
            if !env.totp_secret.is_empty() {
                let code = admin_body.get("code").and_then(Value::as_str).unwrap_or("");
                if !auth::totp_verify(&env.totp_secret, code) {
                    return with_status(json!({"error": "2FA code required to rotate LOCAL_KEY"}), 403);
                }
            }
            let new_key = match admin_body.get("new_key").and_then(Value::as_str).map(str::trim) {
                Some(k) if !k.is_empty() => k.to_string(),
                _ => match auth::random_bytes(32) { // 256-bit key, 64 hex chars
                    Some(rb) => rb.iter().map(|b| format!("{b:02x}")).collect(),
                    None => return with_status(json!({"error": "no rng"}), 500),
                },
            };
            if auth::env_set("LOCAL_KEY", &new_key).is_err() {
                return with_status(json!({"error": "cannot write .env"}), 500);
            }
            return json_res(json!({"ok": true, "local_key": new_key}));
        }
        return with_status(json!({"error": "not found"}), 404);
    }

    if method == Method::GET && path.starts_with("/assets/") {
        let rel = &path["/assets/".len()..];
        if rel.is_empty() || rel.contains("..") || rel.contains('\\') {
            return with_status(json!({"error": "bad asset path"}), 400);
        }
        // NJN_WEB_DIR first (run.sh / the sophia launcher set it), then the
        // repo-relative default — a harness started from any cwd still serves.
        let mut roots: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(dir) = std::env::var("NJN_WEB_DIR") {
            roots.push(std::path::Path::new(&dir).join("assets"));
        }
        roots.push(std::path::Path::new("web").join("assets"));
        let mut found = None;
        for root in roots {
            if let Ok(b) = std::fs::read(root.join(rel)) {
                found = Some(b);
                break;
            }
        }
        return match found {
            Some(bytes) => {
                let etag = etag_of(&bytes);
                if client_has(&parts.headers, &etag) {
                    return Response::builder()
                        .status(304)
                        .header("etag", etag)
                        .body(crate::body::from_bytes(Bytes::new()))
                        .expect("304");
                }
                Response::builder()
                    .header("cache-control", "public, max-age=604800")
                    .header("etag", etag)
                    .header("content-type", mime_for(rel))
                    .body(crate::body::from_bytes(Bytes::from(bytes)))
                    .expect("static response")
            }
            None => with_status(json!({"error": format!("no asset {path}")}), 404),
        }
    } else if method == Method::GET && (path == "/" || path.starts_with("/c/")) {
        // '/' and '/c/<id>' (revisit links) serve the same SPA shell
        let ui = load_web_ui();
        if !ui.is_empty() {
            return html_resp(&parts.headers, ui);
        }
        let cfg = st.cfg.lock().expect("cfg lock");
        return json_res(json!({"harness": true, "upstream": cfg.base}));
    }
    if method == Method::GET && path == "/v1/browser/stream" {
        return browser::stream_response().await;
    }
    if method == Method::GET && path == "/v1/browser/install-status" {
        return json_res(browser::install_status().await);
    }
    if method == Method::POST && path == "/v1/browser/install" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let approve = body.get("approve").and_then(Value::as_bool).unwrap_or(false);
        return json_res(browser::resolve_install(approve).await);
    }
    if method == Method::GET && path == "/v1/face/still" {
        // The app's ambient head: Sophia's portrait, proxied from the face
        // sidecar. Public by design — it is her public face.
        let base = std::env::var("SOPHIA_FACE_SERVER")
            .unwrap_or_else(|_| "http://127.0.0.1:8300".to_string());
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .expect("http client");
        let got = match client.get(format!("{base}/still")).send().await {
            Ok(r) if r.status().is_success() => r.bytes().await.ok(),
            _ => None,
        };
        // No sidecar on this box is a supported state, not an error: answer
        // with an empty success so the ambient bubble stays hidden quietly
        // instead of spraying 502s into every visitor's console.
        return match got {
            Some(b) if !b.is_empty() => hyper::Response::builder()
                .header("cache-control", "no-store")
                .header("content-type", "image/jpeg")
                .body(crate::body::from_bytes(b))
                .expect("resp"),
            _ => hyper::Response::builder()
                .header("cache-control", "no-store")
                .header("x-sophia-face", "absent")
                .body(crate::body::from_bytes(Bytes::new()))
                .expect("resp"),
        };
    }
    if method == Method::GET && path == "/v1/browser/wake" {
        return hyper::Response::builder()
            .header("content-type", "text/html; charset=utf-8")
            .body(crate::body::one_shot("<!doctype html><meta charset=\"utf-8\"><title>sophia agent</title>".into()))
            .expect("static response");
    }
    if method == Method::GET && path == "/v1/browser/shot" {
        return browser::shot().await;
    }
    if method == Method::GET && path == "/health" {
        let cfg = st.cfg.lock().expect("cfg lock");
        return json_res(json!({"status": "ok", "harness": true, "upstream": cfg.base, "terminal_ws": st.ws_port}));
    }
    if method == Method::GET && path == "/v1/stats" {
        return json_res(build_stats(st.clone()).await);
    }
    if method == Method::GET && (path == "/v1/upstream" || path == "/v1/models" || path == "/v1/upstream/models") {
        let cfg = {
            let cfg = st.cfg.lock().expect("cfg lock");
            Cfg { base: cfg.base.clone(), model: cfg.model.clone(), key: cfg.key.clone() }
        };
        if path == "/v1/upstream" {
            // The inference backend is server configuration: exposing it to
            // every session leaks topology; only the admin may read it.
            if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) {
                return with_status(json!({"error": "admin only"}), 403);
            }
            return json_res(json!({"upstream": cfg.base, "model": cfg.model, "key_set": !cfg.key.is_empty()}));
        }
        // Production surfaces list exactly the allow-list — nothing else, not
        // the models/ stand-ins nor extra upstream entries. Local harnesses
        // (no alias configured) keep the merge behavior below.
        if let Some(list) = show_models() {
            let data: Vec<Value> = list
                .into_iter()
                .map(|id| json!({"id": id, "object": "model", "created": 0, "owned_by": "sophia"}))
                .collect();
            return json_res(json!({"object": "list", "data": data}));
        }
        // Models dropped into the repo's models/ dir are always offered: they
        // stand in when the upstream does not answer, and merge into the
        // answer when it does. An explicit ?base= asks about that server
        // alone, so nothing local is folded in there.
        let local = localmodels::scan();
        let (base0, merge_local) = if path == "/v1/upstream/models" {
            match query_param(&parts.uri, "base") {
                // A caller-supplied base URL makes the server fetch an
                // arbitrary address (SSRF): admin-only in LIVE mode.
                Some(_) if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) => {
                    return with_status(json!({"error": "admin only"}), 403);
                }
                Some(base) if upstream::usable_base(&base) => (base, false),
                Some(_) => return with_status(json!({"error": "bad base url"}), 400),
                None => (cfg.base.clone(), true),
            }
        } else {
            (cfg.base.clone(), true)
        };
        let key = if path == "/v1/upstream/models" {
            auth_header(&parts.headers).unwrap_or(cfg.key.clone())
        } else {
            cfg.key.clone()
        };
        let (upstream_text, resolve_failed) = match upstream::resolve(&base0).await {
            None => (None, true),
            Some(base) => {
                let mut req = reqwest_client().get(format!("{base}/models"));
                if !key.is_empty() {
                    req = req.bearer_auth(key);
                }
                (
                    match req.send().await {
                        Ok(res) => res.text().await.ok(),
                        Err(_) => None,
                    },
                    false,
                )
            }
        };
        if let Some(text) = upstream_text.filter(|t| !t.is_empty()) {
            if let Ok(mut value) = serde_json::from_str::<Value>(&text) {
                if value.get("data").and_then(Value::as_array).is_some() {
                    alias_models_list(&mut value, &cfg.model);
                    if merge_local {
                        if let Some(data) = value.get("data").and_then(Value::as_array) {
                            return json_res(localmodels::merge(data, local));
                        }
                    } else {
                        return json_res(value);
                    }
                }
            }
            // Not the shape we expected — pass the upstream body through.
            return Response::builder()
                .header("content-type", "application/json")
                .body(one_shot(text))
                .expect("static response");
        }
        // Upstream unreachable or empty: the models/ dir speaks for itself.
        if merge_local && !local.is_empty() {
            return json_res(json!({"object": "list", "data": local}));
        }
        let msg = if resolve_failed {
            "no OpenAI-compatible backend found (upstream points at this server)"
        } else {
            "upstream models fetch failed"
        };
        return with_status(json!({"error": msg}), 502)
    } else if method == Method::POST && path == "/v1/upstream/test" {
        // Repointing inference (or probing a candidate URL) changes what
        // every session talks to: admin-only in LIVE mode.
        if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let base = body.get("base").and_then(Value::as_str).unwrap_or("");
        if !upstream::usable_base(base) {
            return with_status(json!({"error": "bad base url"}), 400);
        }
        let base = match upstream::resolve(base).await {
            Some(b) => b,
            None => return with_status(json!({"error": "no OpenAI-compatible backend found (upstream points at this server)"}), 502),
        };
        let key = body.get("key").and_then(Value::as_str).unwrap_or("").to_string();
        let mut model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        if model.is_empty() {
            model = st.cfg.lock().expect("cfg lock").model.clone();
        }
        let mut probe = json!({"messages": [{"role": "user", "content": "ping"}], "stream": false, "max_tokens": 1});
        if !model.is_empty() {
            probe["model"] = json!(model);
        }
        let started = std::time::Instant::now();
        let reply = upstream::chat_once(&base, &key, &probe, &st.prompt_tokens).await;
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        let ok = match &reply {
            Some(r) => !r.as_object().is_some_and(|o| o.contains_key("error")),
            None => false,
        };
        let mut out = json!({"ok": ok, "latency_ms": ms});
        if !ok {
            let err = match reply.as_ref().and_then(|r| r.get("error")) {
                Some(Value::Object(obj)) => obj.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
                Some(Value::String(s)) => s.clone(),
                _ => "no response from upstream".to_string(),
            };
            out["error"] = json!(err);
        } else if let Some(usage) = reply.and_then(|r| r.get("usage").cloned()) {
            out["usage"] = usage;
        }
        return json_res(out);
    } else if method == Method::POST && path == "/v1/upstream" {
        // Same as /v1/upstream/test: the backend is a server-wide setting.
        if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let base = body.get("upstream").and_then(Value::as_str).unwrap_or("");
        if !upstream::usable_base(base) {
            return with_status(json!({"error": "upstream must be an http(s) url"}), 400);
        }
        let (up_port, up_host) = split_host_port(base);
        let self_reference = up_port == Some(st.port) && up_host.as_deref().is_some_and(|h| st.own_ips.iter().any(|ip| ip == h));
        // A self-reference only makes sense while resolve() can still route
        // inference somewhere real; saving it with nowhere to go would leave
        // every chat dead-ended, so refuse and say why.
        if self_reference && upstream::resolve(&base).await.is_none() {
            return with_status(
                json!({"error": "this server is the only endpoint reachable — point the base at a model server (or set HARNESS_UPSTREAM on the server); saving this would leave chat with nowhere to route"}),
                400,
            );
        }
        // Self-as-upstream is allowed: it is the default configuration, and
        // upstream::resolve() routes inference to a real OpenAI-compatible API.
        // Only probe reachability when the base points somewhere else.
        if !self_reference {
            let mut pr = reqwest_client().get(format!("{base}/models"));
            // probe with the key the caller supplied, so a gated base (the
            // :2020 proxy, or any public front) answers honestly
            if let Some(k) = body.get("api_key").and_then(Value::as_str).filter(|k| !k.is_empty()) {
                pr = pr.bearer_auth(k);
            }
            let probe = pr.send().await;
            if probe.is_err() {
                return with_status(json!({"error": format!("upstream unreachable: {base}")}), 400);
            }
        }
        {
            let mut cfg = st.cfg.lock().expect("cfg lock");
            cfg.base = base.to_string();
            cfg.model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
            if let Some(key) = body.get("api_key").and_then(Value::as_str) {
                cfg.key = key.to_string();
            }
            save_cfg_file(&cfg.base, &cfg.model);
        }
        return json_res(json!({"ok": true}));
    } else if method == Method::GET && path == "/v1/keys" {
        if !live_env.metering {
            return with_status(json!({"error": "API keys are off — set METERING=true in .env"}), 404);
        }
        let trusted = session.as_ref().map(|s| s.admin).unwrap_or(false) || local || lan_ok;
        if !trusted {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let keys: Vec<Value> = st.api_keys.list().iter().map(|k| k.json()).collect();
        return json_res(json!({"keys": keys}));
    } else if method == Method::POST && path == "/v1/keys" {
        if !live_env.metering {
            return with_status(json!({"error": "API keys are off — set METERING=true in .env"}), 404);
        }
        let trusted = session.as_ref().map(|s| s.admin).unwrap_or(false) || local || lan_ok;
        if !trusted {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let name = b
            .get("user")
            .or_else(|| b.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let token_limit = b.get("token_limit").and_then(Value::as_u64);
        let expires_days = b.get("expires_days").and_then(Value::as_u64);
        return match st.api_keys.generate(&name, token_limit, expires_days) {
            Ok((key, plaintext)) => json_res(json!({
                "id": key.id, "user": key.user, "token_limit": key.token_limit,
                "expires": key.expires, "key": plaintext,
                "note": "the key is shown once — store it now",
            })),
            Err(e) => with_status(json!({"error": e}), 400),
        };
    } else if method == Method::POST && path == "/v1/keys/revoke" {
        if !live_env.metering {
            return with_status(json!({"error": "API keys are off — set METERING=true in .env"}), 404);
        }
        let trusted = session.as_ref().map(|s| s.admin).unwrap_or(false) || local || lan_ok;
        if !trusted {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let Some(b) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let id = b.get("id").and_then(Value::as_str).unwrap_or("");
        if st.api_keys.revoke(id) {
            return json_res(json!({"ok": true}));
        }
        return with_status(json!({"error": "no such (unrevoked) key"}), 404);
    } else if method == Method::GET && path == "/v1/usage" {
        if !live_env.metering {
            return with_status(json!({"error": "metering is off — set METERING=true in .env"}), 404);
        }
        // API callers see their own meter; admins (and loopback/LAN trust)
        // see every key's.
        if let Some(a) = &api_caller {
            return match st.api_keys.get(&a.id) {
                Some(k) => json_res(json!({"key": k.json(), "history": st.api_keys.usage_history(&k.id, 20)})),
                None => with_status(json!({"error": "no such key"}), 404),
            };
        }
        let trusted = session.as_ref().map(|s| s.admin).unwrap_or(false) || local || lan_ok;
        if !trusted {
            return with_status(json!({"error": "admin only"}), 403);
        }
        let keys: Vec<Value> = st.api_keys.list().iter().map(|k| k.json()).collect();
        return json_res(json!({"keys": keys}));
    } else if method == Method::POST && path == "/v1/media" {
        return media_process(&parts.uri, body).await;
    } else if method == Method::POST && path == "/v1/generate" {
        // Per-user image generation API (POST). Identity: a service key
        // (server-to-server, e.g. the comchain "enhance" button) names the
        // library owner in the body; otherwise the signed-in session owns
        // its own library. Nobody else gets in.
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400); };
        let svc_key = std::env::var("SOPHIA_SERVICE_KEY").unwrap_or_default().trim().to_string();
        let hdr = parts.headers.get("x-sophia-service-key").and_then(|v| v.to_str().ok()).unwrap_or("");
        let svc = !svc_key.is_empty() && hdr == svc_key;
        let owner: Option<String> = if svc {
            body.get("user").and_then(Value::as_str).map(lib_owner_of)
        } else {
            session.as_ref().map(|s| lib_owner_of(&s.user))
        };
        let Some(owner) = owner else { return with_status(json!({"error": "service key or session required"}), 401); };
        let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if prompt.is_empty() { return with_status(json!({"error": "prompt required"}), 400); }
        // optional reference image (image-to-image): data: URI or http(s) URL
        let mut imgs: Vec<String> = Vec::new();
        if let Some(src) = body.get("image").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(rest) = src.strip_prefix("data:") {
                if let Some((head, b64)) = rest.split_once(',') {
                    if head.contains("base64") { imgs.push(b64.to_string()); }
                }
            } else if src.starts_with("http://") || src.starts_with("https://") {
                match reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build() {
                    Ok(c) => match c.get(src).send().await {
                        Ok(r) if r.status().is_success() => match r.bytes().await {
                            Ok(b) => imgs.push(b64_encode(&b)),
                            Err(_) => return with_status(json!({"error": "could not read reference image"}), 400),
                        },
                        _ => return with_status(json!({"error": "could not fetch reference image"}), 400),
                    },
                    Err(_) => return with_status(json!({"error": "http client unavailable"}), 500),
                }
            }
        }
        let adm = session.as_ref().map(|s| s.admin).unwrap_or(false);
        let img_cost = if !imgs.is_empty() { agent::rates().image_edit } else { agent::rates().image_std };
        if !adm {
            let (ok, bal) = agent::balance_check(&owner, img_cost);
            if !ok {
                return with_status(json!({"error": format!("this image costs {img_cost} credits; your balance is {bal:.2} — ask an admin to add credits"), "quota": true}), 429);
            }
        }
        let (bytes, ext) = match agent::gen_image_bytes(&prompt, &imgs).await {
            Ok(v) => v,
            Err(e) => return with_status(json!({"error": e}), 502),
        };
        if !adm {
            agent::balance_spend(&owner, img_cost);
        }
        let dir = agent::lib_root().join(&owner);
        if std::fs::create_dir_all(&dir).is_err() { return with_status(json!({"error": "library unavailable"}), 500); }
        let tok = lib_token();
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let name = format!("img-{secs}-{tok}.{ext}");
        if std::fs::write(dir.join(&name), &bytes).is_err() { return with_status(json!({"error": "save failed"}), 500); }
        return json_res(json!({"ok": true, "id": name, "owner": owner, "url": format!("/v1/library/{owner}/{name}")}));
    } else if method == Method::GET && path == "/v1/library" {
        // List a library: own (session) or named (service key).
        let svc_key = std::env::var("SOPHIA_SERVICE_KEY").unwrap_or_default().trim().to_string();
        let hdr = parts.headers.get("x-sophia-service-key").and_then(|v| v.to_str().ok()).unwrap_or("");
        let svc = !svc_key.is_empty() && hdr == svc_key;
        let want = parts.uri.query().and_then(|q| q.split('&').filter_map(|p| p.split_once('=')).find(|(k, _)| *k == "user").map(|(_, v)| v.to_string()));
        let owner: Option<String> = if svc { want.as_deref().map(lib_owner_of) } else { session.as_ref().map(|s| lib_owner_of(&s.user)) };
        let Some(owner) = owner else { return with_status(json!({"error": "service key or session required"}), 401); };
        let mut items: Vec<Value> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(agent::lib_root().join(&owner)) {
            for e in rd.flatten() {
                let p = e.path();
                if !e.path().is_file() { continue; }
                let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                let mtime = e.metadata().ok().and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs()).unwrap_or(0);
                items.push(json!({"name": name, "url": format!("/v1/library/{owner}/{name}"), "mtime": mtime}));
            }
        }
        items.sort_by(|a, b| b["mtime"].as_u64().unwrap_or(0).cmp(&a["mtime"].as_u64().unwrap_or(0)));
        items.truncate(200);
        return json_res(json!({"owner": owner, "items": items}));
    } else if method == Method::GET && path.starts_with("/v1/library/") {
        // Serve one library image: owner session, admin, or service key.
        let rest = &path["/v1/library/".len()..];
        let mut segs = rest.split('/').filter(|s| !s.is_empty());
        let owner_seg = segs.next();
        let file_seg = segs.next();
        let extra = segs.next();
        let (Some(oo), Some(ff)) = (owner_seg.and_then(|o| agent::lib_safe(o)), file_seg.and_then(|f| agent::lib_safe(f))) else {
            return with_status(json!({"error": "bad path"}), 400);
        };
        if extra.is_some() { return with_status(json!({"error": "bad path"}), 400); }
        let svc_key = std::env::var("SOPHIA_SERVICE_KEY").unwrap_or_default().trim().to_string();
        let hdr = parts.headers.get("x-sophia-service-key").and_then(|v| v.to_str().ok()).unwrap_or("");
        let svc = !svc_key.is_empty() && hdr == svc_key;
        let ok = svc || session.as_ref().map(|s| s.admin || lib_owner_of(&s.user) == oo).unwrap_or(false);
        if !ok { return with_status(json!({"error": "login required"}), 401); }
        return match std::fs::read(agent::lib_root().join(&oo).join(&ff)) {
            Ok(bytes) => Response::builder()
                .header("cache-control", "private, max-age=300")
                .header("content-type", mime_for(&ff))
                .body(crate::body::from_bytes(Bytes::from(bytes)))
                .expect("lib response"),
            Err(_) => with_status(json!({"error": "not found"}), 404),
        }
    } else if method == Method::GET && path.starts_with("/v1/lib/") {
        // Token-scoped open link for a generated copy: the unguessable token
        // in the filename IS the credential, so the recipient can open it
        // without a session. Only tokened names pass; everything else falls
        // back to the authenticated /v1/library route.
        let rest = &path["/v1/lib/".len()..];
        let mut segs = rest.split('/').filter(|s| !s.is_empty());
        let (Some(oo), Some(ff)) = (segs.next(), segs.next()) else {
            return with_status(json!({"error": "bad path"}), 400);
        };
        let (Some(owner), Some(file)) = (agent::lib_safe(oo), agent::lib_safe(ff)) else {
            return with_status(json!({"error": "bad path"}), 400);
        };
        if !lib_tokened(&file) {
            return with_status(json!({"error": "not a tokened file"}), 403);
        }
        return match std::fs::read(agent::lib_root().join(&owner).join(&file)) {
            Ok(bytes) => Response::builder()
                .header("cache-control", "private, max-age=300")
                .header("content-type", mime_for(&file))
                .body(crate::body::from_bytes(Bytes::from(bytes)))
                .expect("lib response"),
            Err(_) => with_status(json!({"error": "not found"}), 404),
        }
    } else if method == Method::GET && path == "/v1/storage" {
        let user = session
            .as_ref()
            .map(|s| s.user.clone())
            .unwrap_or_else(|| "anon".to_string());
        let ws = st
            .workspace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        return json_res(crate::storage::status(&user, ws.as_deref()));
    } else if method == Method::POST && path == "/v1/agent" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        return agent::run(st, body, session.as_ref(), caller_token.as_deref()).await;
    } else if method == Method::POST && path == "/v1/agent/snapshot" {
        // workspace tree for the sidebar chat's checkpoint stack
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        // Checkpoints read/write the host filesystem: admin-only, like the
        // rest of the host surface. Non-admins get their box, not the host.
        if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) {
            return with_status(json!({"error": "checkpoints are unavailable inside your sandbox"}), 403);
        }
        match agent::ws_from_body_gated(&body, session.as_ref(), caller_token.as_deref()).await {
            Some(ws) if ws.is_dir() => return json_res(agent::snapshot_ws(&ws)),
            _ => return with_status(json!({"error": "workspace is not a directory"}), 400),
        }
    } else if method == Method::POST && path == "/v1/agent/restore" {
        // undo a checkpoint: put the workspace back to its snapshot
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        // Checkpoints read/write the host filesystem: admin-only, like the
        // rest of the host surface. Non-admins get their box, not the host.
        if live && !session.as_ref().map(|s| s.admin).unwrap_or(false) {
            return with_status(json!({"error": "checkpoints are unavailable inside your sandbox"}), 403);
        }
        match agent::ws_from_body_gated(&body, session.as_ref(), caller_token.as_deref()).await {
            Some(ws) if ws.is_dir() => {
                let snap = body.get("snapshot").cloned().unwrap_or(json!({"files": []}));
                return json_res(agent::restore_ws(&ws, &snap));
            }
            _ => return with_status(json!({"error": "workspace is not a directory"}), 400),
        }
    } else if method == Method::POST && path == "/v1/browser/tool" {
        let Some(args) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        return match browser::run(&args).await {
            Ok(out) => json_res(json!({"ok": true, "output": out})),
            Err(e) => json_res(json!({"ok": false, "error": e})),
        };
    } else if method == Method::POST && path == "/v1/chat/completions" {
        let Some(mut body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let requested = body.get("model").and_then(Value::as_str).unwrap_or("");
        if requested.is_empty() {
            let cfg_model = st.cfg.lock().expect("cfg lock").model.clone();
            if cfg_model.is_empty() {
                return with_status(json!({"error": "no model: set 'model' in the request or --model"}), 400);
            }
            body["model"] = json!(cfg_model);
        }
        let api_id = api_caller.as_ref().map(|a| a.id.clone());
        if let Some(id) = &api_id {
            if st.api_keys.quota_exceeded(id) {
                return with_status(json!({"error": "api key quota exceeded — token limit reached"}), 429);
            }
        }
        // An API key is the caller's credential, not the upstream's: never
        // forward it as the upstream Authorization.
        let fwd_auth = if api_caller.is_some() { None } else { auth_header(&parts.headers) };
        // Text billing: non-admin sessions pay from their credit balance at
        // the configured tier; admins are exempt (they own the meter).
        let bill_user = session.as_ref().filter(|s| !s.admin).map(|s| s.user.clone());
        return upstream::stream_chat(st, body, fwd_auth, api_id, bill_user).await;
    }
    with_status(json!({"error": format!("no route for {method} {path}")}), 404)
}

fn mime_for(name: &str) -> &'static str {
    match name.rsplit_once('.').map(|(_, ext)| ext) {
        Some("png") => "image/png",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("woff2") => "font/woff2",
        Some("css") => "text/css",
        Some("js") => "text/javascript",
        _ => "application/octet-stream",
    }
}

/// Stable cache validator for a byte slice (change detection, not security).
fn etag_of(bytes: &[u8]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    format!("\"{:016x}\"", h.finish())
}

/// True when the client already holds exactly this representation.
fn client_has(parts: &hyper::header::HeaderMap, etag: &str) -> bool {
    parts
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.split(',').any(|c| c.trim() == etag || c.trim() == "*"))
        .unwrap_or(false)
}

/// HTML page with conditional-request support: a revisit costs a 0-byte 304
/// instead of re-downloading the whole page through the tunnel.
fn html_resp(parts: &hyper::header::HeaderMap, html: String) -> hyper::Response<crate::body::Chan> {
    let etag = etag_of(html.as_bytes());
    if client_has(parts, &etag) {
        return hyper::Response::builder()
            .status(304)
            .header("etag", etag)
            .body(crate::body::from_bytes(Bytes::new()))
            .expect("304");
    }
    hyper::Response::builder()
        .header("cache-control", "no-store")
        .header("etag", etag)
        .header("content-type", "text/html; charset=utf-8")
        .body(crate::body::one_shot(html))
        .expect("static response")
}

/// The production show-list: which model names this surface may list and
/// serve. None when no production alias is configured (local harnesses keep
/// the raw engine list plus models/ stand-ins). SOPHIA_SHOW_MODELS overrides
/// the default (the public alias alone); it is server config — there is no
/// user-facing way to widen it.
pub(crate) fn show_models() -> Option<Vec<String>> {
    let pub_name = crate::upstream::public_model().map(|(p, _)| p);
    let explicit = std::env::var("SOPHIA_SHOW_MODELS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect::<Vec<String>>()
        })
        .filter(|v| !v.is_empty());
    if let Some(v) = explicit {
        return Some(v);
    }
    pub_name.map(|p| vec![p])
}

/// Rename the engine's model to its public alias in a /models listing, so
/// terminal clients on the production surface never see the raw id.
fn alias_models_list(value: &mut serde_json::Value, cfg_model: &str) {
    let Some((pub_name, internal)) = crate::upstream::public_model() else { return };
    let Some(data) = value.get_mut("data").and_then(serde_json::Value::as_array_mut) else { return };
    let internal = if !internal.is_empty() {
        internal
    } else if !cfg_model.is_empty() && cfg_model != pub_name {
        cfg_model.to_string()
    } else if data.len() == 1 {
        data[0].get("id").and_then(serde_json::Value::as_str).unwrap_or("").to_string()
    } else {
        return;
    };
    for e in data.iter_mut() {
        if e.get("id").and_then(serde_json::Value::as_str) == Some(internal.as_str()) {
            e["id"] = serde_json::Value::String(pub_name.clone());
        }
    }
}

fn split_host_port(base: &str) -> (Option<u16>, Option<String>) {
    let rest = base.split_once("://").map(|(_, r)| r).unwrap_or("");
    let hostport = rest.split(['/', '?']).next().unwrap_or("");
    match hostport.rsplit_once(':') {
        Some((host, port)) => (port.parse().ok(), Some(host.to_string())),
        None => (None, Some(hostport.to_string())),
    }
}

fn reqwest_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        // Total cap per request: a half-dead sandboxd (accepts TCP, never
        // answers) must not pin a proxy task forever — that is how the
        // 2026-12-20 freeze happened. Streaming inference has its own
        // client (upstream.rs) and is NOT affected by this cap.
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .unwrap_or_default()
}

/// Active sessions per user (the harness persists them to disk).
fn admin_sessions_map() -> std::collections::HashMap<String, u64> {
    let mut sessions: std::collections::HashMap<String, u64> = Default::default();
    if let Ok(text) = std::fs::read_to_string(auth::Auth::sessions_path()) {
        if let Ok(map) = serde_json::from_str::<serde_json::Map<String, Value>>(&text) {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            for v in map.values() {
                if v.get("expires").and_then(Value::as_u64).unwrap_or(0) > now {
                    if let Some(u) = v.get("user").and_then(Value::as_str) {
                        *sessions.entry(u.to_string()).or_default() += 1;
                    }
                }
            }
        }
    }
    sessions
}

/// Usernames under management: every account plus anyone still holding a key.
fn admin_usernames(env: &auth::Env, st: &State) -> Vec<String> {
    let mut names: Vec<String> = env.accounts.iter().map(|(u, _, _)| u.clone()).collect();
    // accounts that no longer exist but still hold keys stay visible
    for k in st.api_keys.list() {
        if !names.contains(&k.user) {
            names.push(k.user);
        }
    }
    names.sort();
    names
}

/// One page of the admin user list. `q` filters on username or on the cached
/// member display name (so a search never waits on the stats service); the
/// returned page's names resolve in parallel, 4 s cap each, and cache ten
/// minutes. Paging keeps the console alive at a million accounts.
async fn admin_users_page(env: &auth::Env, st: &State, q: &str, offset: usize, limit: usize) -> Value {
    let sessions = admin_sessions_map();
    let mut names = admin_usernames(env, st);
    if !q.is_empty() {
        let ql = q.to_lowercase();
        names.retain(|n| {
            n.to_lowercase().contains(&ql)
                || agent::member_name_peek(n).map(|x| x.to_lowercase().contains(&ql)).unwrap_or(false)
        });
    }
    let total = names.len();
    let page: Vec<String> = names.into_iter().skip(offset).take(limit).collect();
    let resolved = futures_util::future::join_all(page.iter().map(|u| agent::member_display_name(u))).await;
    let name_of: std::collections::HashMap<&str, String> = page
        .iter()
        .zip(resolved.into_iter())
        .filter_map(|(u, n)| n.map(|n| (u.as_str(), n)))
        .collect();
    let users: Vec<Value> = page
        .iter()
        .map(|u| {
            let (keys, active, tokens, last_used) = st.api_keys.stats(u);
            json!({
                "user": u,
                "name": name_of.get(u.as_str()),
                "admin": env.admins.iter().any(|a| a == u),
                "in_accounts": env.accounts.iter().any(|(n, _, _)| n == u),
                "totp": st.auth.has_user_totp(u),
                "sessions": sessions.get(u).copied().unwrap_or(0),
                "keys": keys,
                "keys_active": active,
                "tokens": tokens,
                "last_used": last_used,
            })
        })
        .collect();
    json!({ "users": users, "total": total, "offset": offset, "limit": limit })
}

/// Paths that belong to tools/sandboxd.py (drive/filesystem + sandbox APIs)
/// and should be proxied there instead of handled by the harness itself.
fn is_sandboxd_path(path: &str) -> bool {
    path.starts_with("/v1/drive")
        || path.starts_with("/v1/fs/")
        || path.starts_with("/v1/preview/")
        || path.starts_with("/p/")
        || path == "/v1/pool"
        || path.starts_with("/v1/pool/")
        || path.starts_with("/v1/sandboxes")
        || path.starts_with("/v1/ui-state")
        || path == "/v1/production"
        || path == "/v1/live/status"
}

/// Reverse-proxy a sandboxd API request over loopback. The browser only ever
/// talks to the harness (same origin); this forwards method, query, the auth /
/// tenant / key headers, and the body to sandboxd, and streams the response
/// back. Auth is not re-implemented here: the LIVE gate already required a
/// session, and sandboxd re-validates the forwarded X-Sophia-Token itself.
async fn proxy_sandboxd(method: Method, target: String, hdrs: Vec<(&str, String)>, body: Incoming) -> Response<Chan> {
    use http_body_util::BodyExt;
    let base = std::env::var("SANDBOXD_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8091".to_string());
    let base = base.trim_end_matches('/');
    let url = format!("{}{}", base, target);
    let payload = body.collect().await.ok().map(|b| b.to_bytes());
    let rmethod = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut req = reqwest_client().request(rmethod, &url);
    for (name, value) in &hdrs {
        req = req.header(*name, value.clone());
    }
    if let Some(bytes) = payload {
        req = req.body(bytes);
    }
    match req.send().await {
        Ok(up) => {
            // read status + the headers we forward before consuming the body
            let status = up.status().as_u16();
            let ct = up.headers().get("content-type").and_then(|v| v.to_str().ok()).map(str::to_string);
            let cd = up.headers().get("content-disposition").and_then(|v| v.to_str().ok()).map(str::to_string);
            // Security headers must survive the proxy hop: the sandbox CSP
            // keeps tenant HTML in an opaque origin even through this hop.
            let csp = up.headers().get("content-security-policy").and_then(|v| v.to_str().ok()).map(str::to_string);
            let bytes = up.bytes().await.unwrap_or_default();
            let mut builder = Response::builder().status(status);
            if let Some(ct) = ct {
                builder = builder.header(header::CONTENT_TYPE, ct);
            }
            if let Some(cd) = cd {
                builder = builder.header(header::CONTENT_DISPOSITION, cd);
            }
            if let Some(csp) = csp {
                builder = builder.header("content-security-policy", csp);
            }
            builder
                .header(header::CONTENT_LENGTH, bytes.len())
                .body(body::from_bytes(bytes))
                .expect("proxy response")
        }
        Err(_) => with_status(json!({"error": "sandboxd unreachable"}), 502),
    }
}


mod preread {
    use std::io;
    use std::task::{Context, Poll};
    use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

    /// A TcpStream whose leading bytes (a peeked request head) are replayed
    /// before delegating to the socket.
    pub struct PreRead {
        buf: Vec<u8>,
        pos: usize,
        inner: tokio::net::TcpStream,
    }

    impl PreRead {
        pub fn new(buf: Vec<u8>, inner: tokio::net::TcpStream) -> Self {
            Self { buf, pos: 0, inner }
        }
    }

    impl AsyncRead for PreRead {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            let this = &mut *self;
            if this.pos < this.buf.len() {
                let n = (this.buf.len() - this.pos).min(buf.remaining());
                buf.put_slice(&this.buf[this.pos..this.pos + n]);
                this.pos += n;
                return Poll::Ready(Ok(()));
            }
            tokio::io::AsyncRead::poll_read(std::pin::Pin::new(&mut this.inner), cx, buf)
        }
    }

    impl AsyncWrite for PreRead {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            tokio::io::AsyncWrite::poll_write(std::pin::Pin::new(&mut self.inner), cx, buf)
        }
        fn poll_flush(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<io::Result<()>> {
            tokio::io::AsyncWrite::poll_flush(std::pin::Pin::new(&mut self.inner), cx)
        }
        fn poll_shutdown(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<io::Result<()>> {
            tokio::io::AsyncWrite::poll_shutdown(std::pin::Pin::new(&mut self.inner), cx)
        }
    }
}

struct Svc {
    st: Shared,
    /// peer address of the connection — feeds the local/external gate
    peer: Option<SocketAddr>,
}

impl hyper::service::Service<Request<Incoming>> for Svc {
    type Response = Response<Chan>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Chan>, Infallible>> + Send>>;

    fn call(&self, req: Request<Incoming>) -> Self::Future {
        let st = self.st.clone();
        let mut req = req;
        if let Some(peer) = self.peer {
            req.extensions_mut().insert(peer);
        }
        let origin = req
            .headers()
            .get(header::ORIGIN)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        Box::pin(async move {
            // Browser clients on other machines talk to this harness directly
            // (Models dialog Test/Fetch), so every response carries CORS and
            // preflights are answered here.
            if req.method() == Method::GET && req.uri().path() == "/ws/stats" {
                let upgrading = req
                    .headers()
                    .get(header::UPGRADE)
                    .is_some()
                    && req
                        .headers()
                        .get(header::CONNECTION)
                        .and_then(|v| v.to_str().ok())
                        .map(|s| s.to_ascii_lowercase().contains("upgrade"))
                        .unwrap_or(false);
                if upgrading {
                    // Same gate as route(): local peers pass; everyone else
                    // needs a configured public-domain Origin (browsers always
                    // send one on WS handshakes), the access key, or a session
                    // token.
                    let peer: Option<SocketAddr> = req.extensions().get::<SocketAddr>().copied();
                    let host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
                    let local = peer.map(|p| p.ip().is_loopback()).unwrap_or(false) && host_header_is_loopback(host);
                    let key_ok = auth::access_key_ok(&req.headers(), &req.uri());
                    let origin_ok = auth::origin_allowed(&req.headers());
                    let token_ok = auth::token_from_query(&req.uri()).map(|t| st.auth.verify(&t).is_some()).unwrap_or(false);
                    if !local && !key_ok && !origin_ok && !token_ok {
                        let mut resp = Response::new(body::from_bytes(Bytes::new()));
                        *resp.status_mut() = hyper::StatusCode::UNAUTHORIZED;
                        return Ok(resp);
                    }
                    let up = hyper::upgrade::on(req);
                    let mut resp = Response::new(body::from_bytes(Bytes::new()));
                    *resp.status_mut() = hyper::StatusCode::SWITCHING_PROTOCOLS;
                    resp.headers_mut()
                        .insert(header::UPGRADE, hyper::header::HeaderValue::from_static("websocket"));
                    resp.headers_mut()
                        .insert(header::CONNECTION, hyper::header::HeaderValue::from_static("Upgrade"));
                    let st2 = st.clone();
                    tokio::spawn(async move {
                        if let Ok(socket) = up.await {
                            stats_ws(st2, socket).await;
                        }
                    });
                    return Ok(resp);
                }
            }
            if req.method() == Method::OPTIONS {
                let mut resp = Response::new(body::from_bytes(Bytes::new()));
                *resp.status_mut() = hyper::StatusCode::NO_CONTENT;
                cors_headers(&mut resp, origin.as_deref());
                return Ok(resp);
            }
            let want_br = req
                .headers()
                .get(header::ACCEPT_ENCODING)
                .and_then(|v| v.to_str().ok())
                .map(|v| {
                    v.split(',').any(|part| {
                        let (name, params) = part.split_once(';').unwrap_or((part, ""));
                        name.trim().eq_ignore_ascii_case("br") && !params.contains("q=0")
                    })
                })
                .unwrap_or(false);
            let method = req.method().clone();
            let mut resp = route(req, st).await;
            cors_headers(&mut resp, origin.as_deref());
            Ok(maybe_brotli(resp, want_br, method))
        })
    }
}

/// Brotli-compress complete, compressible responses by default. Skips: no `br`
/// in Accept-Encoding, HEAD, 1xx/204/304, already-encoded bodies, streamed
/// bodies, payloads under 512 bytes, and anything that doesn't get smaller.
/// SOPHIA_COMPRESS=0 turns the whole thing off.
fn maybe_brotli(resp: Response<Chan>, want_br: bool, method: Method) -> Response<Chan> {
    if !want_br || method == Method::HEAD {
        return resp;
    }
    if std::env::var("SOPHIA_COMPRESS").map(|v| v == "0").unwrap_or(false) {
        return resp;
    }
    let code = resp.status().as_u16();
    if (100..200).contains(&code) || code == 204 || code == 304 {
        return resp;
    }
    if resp.headers().contains_key(header::CONTENT_ENCODING) {
        return resp;
    }
    let compressible = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| {
            let ct = ct.split(';').next().unwrap_or("").trim();
            ct.starts_with("text/")
                || ct.ends_with("+json")
                || ct.ends_with("+xml")
                || matches!(
                    ct,
                    "application/json"
                        | "application/javascript"
                        | "application/xml"
                        | "application/x-www-form-urlencoded"
                        | "image/svg+xml"
                )
        })
        .unwrap_or(false);
    if !compressible {
        return resp;
    }
    let Some(orig) = resp.body().orig_bytes() else { return resp };
    if orig.len() < 512 {
        return resp;
    }
    let mut enc = brotli::CompressorWriter::new(Vec::new(), 4096, 5, 22);
    if enc.write_all(orig).is_err() {
        return resp;
    }
    let _ = enc.flush();
    let compressed = enc.into_inner();
    let clen = compressed.len();
    if clen >= orig.len() {
        return resp;
    }
    let mut out = Response::builder()
        .status(resp.status())
        .body(body::from_bytes(Bytes::from(compressed)))
        .expect("compressed response");
    for (k, v) in resp.headers().iter() {
        if k == header::CONTENT_LENGTH {
            continue;
        }
        out.headers_mut().insert(k.clone(), v.clone());
    }
    out.headers_mut().insert(header::CONTENT_ENCODING, header::HeaderValue::from_static("br"));
    out.headers_mut().insert(header::VARY, header::HeaderValue::from_static("accept-encoding"));
    out.headers_mut().insert(header::CONTENT_LENGTH, header::HeaderValue::from(clen));
    out
}

fn cors_headers(resp: &mut Response<Chan>, origin: Option<&str>) {
    let h = resp.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, POST, PUT, DELETE, OPTIONS".parse().expect("static header"));
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, "content-type, authorization, x-sophia-token, x-sophia-api-key, x-sophia-local-key, x-sophia-tenant, x-sophia-access-key".parse().expect("static header"));
    // Echo the Origin only for loopback dev and configured public-domain
    // pages; every other origin gets no ACAO header at all, so cross-origin
    // scripts from random websites cannot read responses.
    if let Some(origin) = origin.filter(|o| auth::cors_origin_allowed(o)) {
        if let Ok(v) = header::HeaderValue::from_str(origin) {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
            h.insert(header::VARY, header::HeaderValue::from_static("origin"));
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(args) = parse_args(&argv) else { return Ok(()) };

    // Exposed beyond loopback → registered sessions (or the access key) are
    // mandatory even if .env says LIVE=false.
    if !bind_is_loopback(&args.host) {
        auth::force_live();
        eprintln!("[harness] non-loopback bind {}: live mode forced — registered sessions or the access key are required", args.host);
    }

    let (file_base, file_model) = load_cfg_file();
    let base = if !file_base.is_empty() {
        file_base
    } else if !args.upstream.is_empty() {
        args.upstream
    } else {
        // default: this server itself; upstream::resolve() detects the
        // self-reference and routes inference to a real OpenAI-compatible API
        format!("http://127.0.0.1:{}/v1", args.port)
    };
    upstream::set_self_port(args.port);
    let model = if !file_model.is_empty() { file_model } else { args.model };

    let st = Arc::new(State {
        workspace: std::sync::Mutex::new(None),
        auth: Arc::new(auth::Auth::default()),
        invites: Arc::new(invites::InviteStore::new()),
        api_keys: Arc::new(apikeys::ApiKeyStore::new()),
        ws_port: terminal::ws_port(args.port),
        cfg: Mutex::new(Cfg { base, model, key: String::new() }),
        active: AtomicI64::new(0),
        prompt_tokens: AtomicI64::new(0),
        own_ips: own_ips(),
        port: args.port,
    });
    st.auth.load_sessions(); // survive restarts: reload persisted sessions
    let upstream = st.cfg.lock().expect("cfg lock").base.clone();
    eprintln!("[harness] serving on {}:{}, upstream {upstream}", args.host, args.port);
    tokio::spawn(terminal::serve(st.clone(), terminal::ws_port(args.port)));
    if auth::current_env().voice {
        tokio::spawn(voice::serve(st.clone(), voice::voice_port(args.port)));
    }
    crate::browser::set_port(args.port);

    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    let builder = hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
    // Extra sockets (e.g. a loopback-only mirror of the exposed bind): same
    // service, same accept loop, spawned alongside the primary one.
    for spec in &args.also {
        let (h, p) = match spec.rsplit_once(':') {
            Some((h, p)) => (h, p),
            None => {
                eprintln!("[harness] --also expects HOST:PORT, got {spec:?}");
                std::process::exit(2);
            }
        };
        let port: u16 = match p.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("[harness] --also bad port in {spec:?}");
                std::process::exit(2);
            }
        };
        let extra = match tokio::net::TcpListener::bind((h, port)).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[harness] --also {spec}: bind failed: {e}");
                std::process::exit(1);
            }
        };
        eprintln!("[harness] also serving on {h}:{port}");
        let b = hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
        let st_for_socket = st.clone();
        tokio::spawn(async move {
            if let Err(e) = accept_loop(extra, st_for_socket, b).await {
                eprintln!("[harness] also-socket accept loop ended: {e}");
            }
        });
    }
    accept_loop(listener, st.clone(), builder).await
}

/// Accept loop shared by the primary socket and every `--also` extra: peek the
/// request head for WebSocket upgrades, gate the raw WS routes, hand everything
/// else to the hyper service.
async fn accept_loop(
    listener: tokio::net::TcpListener,
    st: Arc<State>,
    builder: hyper_util::server::conn::auto::Builder<hyper_util::rt::TokioExecutor>,
) -> Result<(), Box<dyn std::error::Error>> {
    loop {
        let (mut stream, peer_addr) = listener.accept().await?;
        // Peek the request head so WebSocket upgrades are caught before hyper
        // sees them (tungstenite needs the raw handshake bytes).
        let mut head: Vec<u8> = Vec::with_capacity(256);
        let mut tmp = [0u8; 1024];
        loop {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            head.extend_from_slice(&tmp[..n]);
            if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() >= 8192 {
                break;
            }
        }
        let ws_kind = match head.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(p) => {
                let text = String::from_utf8_lossy(&head[..p + 4]).to_ascii_lowercase();
                if !text.contains("upgrade: websocket") {
                    None
                } else if text.starts_with("get /ws/stats") {
                    Some("stats")
                } else if text.starts_with("get /v1/voice") {
                    Some("voice")
                } else if text.starts_with("get /v1/face") {
                    Some("face")
                } else {
                    None
                }
            }
            None => None,
        };
        if ws_kind.as_deref() == Some("voice") {
            // The call surface: dark unless SOPHIA_VOICE is set in an
            // untracked .env, and a session-gated call when it is.
            if !auth::current_env().voice {
                let _ = stream
                    .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                    .await;
                continue;
            }
            let head_l = String::from_utf8_lossy(&head).to_ascii_lowercase();
            let token_ok = head_query(&head_l)
                .into_iter()
                .find(|(k, _)| k == "token")
                .and_then(|(_, v)| st.auth.verify(&v))
                .is_some();
            // Same gate as the stats socket: local peers (loopback peer AND
            // loopback Host) pass without a token — a local admin session
            // has none, and without this the call UI retry-loops on 401s.
            let host = head_header(&head_l, "host").unwrap_or_default();
            let local = peer_addr.ip().is_loopback() && host_header_is_loopback(&host);
            if auth::current_env().live && !local && !token_ok {
                let _ = stream
                    .write_all(b"HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                    .await;
                continue;
            }
            let st2 = st.clone();
            tokio::spawn(async move {
                let pr = preread::PreRead::new(head, stream);
                if let Some((ws, member)) = voice::handshake(pr, st2.clone(), local).await {
                    voice::session(st2, ws, member).await;
                }
            });
            continue;
        }
        if ws_kind.as_deref() == Some("face") {
            // Talking-head frames: same session gate as a call, own socket.
            let head_l = String::from_utf8_lossy(&head).to_ascii_lowercase();
            let token_ok = head_query(&head_l)
                .into_iter()
                .find(|(k, _)| k == "token")
                .and_then(|(_, v)| st.auth.verify(&v))
                .is_some();
            let host = head_header(&head_l, "host").unwrap_or_default();
            let local = peer_addr.ip().is_loopback() && host_header_is_loopback(&host);
            if auth::current_env().live && !local && !token_ok {
                let _ = stream
                    .write_all(b"HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                    .await;
                continue;
            }
            let st2 = st.clone();
            tokio::spawn(async move {
                let pr = preread::PreRead::new(head, stream);
                voice::face_proxy(pr, st2, local).await;
            });
            continue;
        }
        let is_ws = ws_kind.as_deref() == Some("stats");
        if is_ws {
            // Same gate as route(): local peers pass; everyone else needs a
            // configured public-domain Origin (browsers always send one on WS
            // handshakes), the access key, or a session token.
            let head_l = String::from_utf8_lossy(&head).to_ascii_lowercase();
            let host = head_header(&head_l, "host").unwrap_or_default();
            let local = peer_addr.ip().is_loopback() && host_header_is_loopback(&host);
            let key_ok = {
                let expected = auth::current_env().access_key;
                let presented = head_query(&head_l)
                    .into_iter()
                    .find(|(k, _)| k == "access_key")
                    .map(|(_, v)| v)
                    .or_else(|| head_header(&head_l, "x-sophia-access-key"));
                auth::access_key_matches(&expected, presented)
            };
            let origin_ok = head_header(&head_l, "origin").map(|o| auth::origin_url_ok(&o)).unwrap_or(false)
                || head_header(&head_l, "referer").map(|r| auth::origin_url_ok(&r)).unwrap_or(false);
            let token_ok = head_query(&head_l)
                .into_iter()
                .find(|(k, _)| k == "token")
                .and_then(|(_, v)| st.auth.verify(&v))
                .is_some();
            if !local && !key_ok && !origin_ok && !token_ok {
                let _ = stream.write_all(b"HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").await;
                continue;
            }
            let st2 = st.clone();
            tokio::spawn(async move {
                let pr = preread::PreRead::new(head, stream);
                if let Ok(mut ws) = tokio_tungstenite::accept_async(pr).await {
                    use futures_util::SinkExt;
                    use tokio_tungstenite::tungstenite::Message;
                    loop {
                        let stats = build_stats(st2.clone()).await;
                        if ws.send(Message::Text(stats.to_string().into())).await.is_err() {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    }
                }
            });
            continue;
        }
        let svc = Svc { st: st.clone(), peer: Some(peer_addr) };
        let builder = builder.clone();
        let pr = preread::PreRead::new(head, stream);
        tokio::spawn(async move {
            let _ = builder.serve_connection(TokioIo::new(pr), svc).await;
        });
    }
}
