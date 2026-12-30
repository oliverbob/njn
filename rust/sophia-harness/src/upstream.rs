//! Upstream access: buffered chat calls and the streaming completions proxy.
use std::sync::atomic::AtomicI64;

use futures_util::StreamExt;

use crate::state::{sse_res, State};

pub fn usable_base(base: &str) -> bool {
    (base_start(base)) && !base.contains('\'') && !base.contains('\n')
}

fn base_start(base: &str) -> bool {
    base.starts_with("http://") || base.starts_with("https://")
}

// ── self-reference detection ────────────────────────────────────────────────
// The harness may legitimately be configured with its own address as upstream
// (the default). Rather than proxying requests back into itself, inference is
// routed to the first reachable standard OpenAI-compatible endpoint.

static SELF_PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
static RESOLVED: std::sync::OnceLock<std::sync::Mutex<Option<String>>> =
    std::sync::OnceLock::new();

pub fn set_self_port(port: u16) {
    SELF_PORT.store(port, std::sync::atomic::Ordering::Relaxed);
}

fn origin_port(base: &str) -> Option<u16> {
    let (rest, default) = if let Some(r) = base.strip_prefix("http://") {
        (r, 80)
    } else if let Some(r) = base.strip_prefix("https://") {
        (r, 443)
    } else {
        return None;
    };
    let hostport = rest.split(['/', '?']).next().unwrap_or("");
    if let Some((_, p)) = hostport.rsplit_once(':') {
        return p.parse().ok();
    }
    Some(default)
}

/// True when `base` points back at THIS server: same listen port AND a host
/// that is this machine (loopback or one of our own addresses). Port alone is
/// not enough — a harness on :8003 must not mistake a remote engine that
/// happens to also use :8003 for itself (that misroute sent chats to local
/// ollama and answered "model not found").
pub fn is_self(base: &str) -> bool {
    let self_port = SELF_PORT.load(std::sync::atomic::Ordering::Relaxed);
    if self_port == 0 || origin_port(base) != Some(self_port) {
        return false;
    }
    host_is_local(base)
}

/// Is `base`'s host this machine (loopback, one of our own addresses, or a
/// name that resolves to either)? Hostname bases that point at us still count
/// as self — otherwise a self-referencing base would loop forever.
fn host_is_local(base: &str) -> bool {
    let rest = base.split_once("://").map(|(_, r)| r).unwrap_or(base);
    let hostport = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = hostport.rsplit_once('@').map(|(_, h)| h).unwrap_or(hostport);
    let host = match hostport.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()) => h,
        _ => hostport,
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if matches!(host, "" | "localhost") {
        return true;
    }
    let own: Vec<std::net::IpAddr> = crate::own_ips().iter().filter_map(|s| s.parse().ok()).collect();
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return own.contains(&ip) || ip.is_loopback();
    }
    std::net::ToSocketAddrs::to_socket_addrs(&(host, 0u16))
        .map(|mut addrs| addrs.any(|a| own.contains(&a.ip()) || a.ip().is_loopback()))
        .unwrap_or(false)
}

/// Ordered OpenAI-compatible endpoints to try when the configured upstream is
/// this server itself: env override first, then the usual local defaults.
fn candidates() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Ok(env) = std::env::var("SOPHIA_INFER_ENDPOINTS") {
        for part in env.split(',') {
            let part = part.trim();
            if !part.is_empty() {
                out.push(part.to_string());
            }
        }
    }
    for default in [
        "http://127.0.0.1:8003/v1",
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:1234/v1",
        "http://127.0.0.1:8080/v1",
    ] {
        out.push(default.to_string());
    }
    out.dedup();
    out
}

async fn probe(base: &str) -> bool {
    match client(3).get(format!("{base}/models")).send().await {
        Ok(resp) => resp.status().is_success(),
        Err(_) => false,
    }
}

/// Effective inference base: a configured base that points back at this server
/// (the default configuration) is replaced by the first reachable standard
/// OpenAI-compatible endpoint; the winner is cached.
pub async fn resolve(base: &str) -> Option<String> {
    if !is_self(base) {
        return Some(base.to_string());
    }
    let cache = RESOLVED.get_or_init(|| std::sync::Mutex::new(None));
    if let Some(cached) = cache.lock().expect("resolve lock").clone() {
        return Some(cached);
    }
    for candidate in candidates() {
        if is_self(&candidate) {
            continue;
        }
        if probe(&candidate).await {
            *cache.lock().expect("resolve lock") = Some(candidate.clone());
            return Some(candidate);
        }
    }
    None
}

fn client(timeout_s: u64) -> reqwest::Client {
    let mut builder = reqwest::Client::builder();
    if timeout_s > 0 {
        builder = builder.timeout(std::time::Duration::from_secs(timeout_s));
    }
    builder
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap_or_default()
}

/// Public alias for production surfaces: with SOPHIA_MODEL_PUBLIC set the
/// harness presents (and accepts) the engine's model under that name; the
/// internal id comes from SOPHIA_MODEL_INTERNAL. Local harnesses set neither,
/// so they keep the raw name end to end.
pub fn public_model() -> Option<(String, String)> {
    let pub_name = std::env::var("SOPHIA_MODEL_PUBLIC")
        .ok()
        .filter(|s| !s.trim().is_empty())?;
    let internal = std::env::var("SOPHIA_MODEL_INTERNAL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_default();
    Some((pub_name, internal))
}

/// Rewrite a request body carrying the public name to the internal id.
/// `cfg_model` is the fallback internal id when env does not name one.
fn rewrite_public_model(body: &mut serde_json::Value, cfg_model: &str) {
    let Some((pub_name, internal)) = public_model() else { return };
    let cur = body.get("model").and_then(serde_json::Value::as_str).unwrap_or("");
    if cur != pub_name {
        return;
    }
    let target = if !internal.is_empty() {
        internal
    } else if !cfg_model.is_empty() && cfg_model != pub_name {
        cfg_model.to_string()
    } else {
        return;
    };
    body["model"] = serde_json::Value::String(target);
}

/// Buffered chat completion with one retry, mirroring `chat_once_with`.
pub async fn chat_once(base: &str, key: &str, body: &serde_json::Value, prompt_tokens: &AtomicI64) -> Option<serde_json::Value> {
    let mut owned = body.clone();
    rewrite_public_model(&mut owned, "");
    for attempt in 0..2 {
        let mut req = client(300).post(format!("{base}/chat/completions")).json(&owned);
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
        if let Ok(res) = req.send().await {
            if let Ok(mut value) = res.json::<serde_json::Value>().await {
                if value.is_object() {
                    note_usage(&value, prompt_tokens);
                    echo_public_model(&mut value);
                    return Some(value);
                }
            }
        }
        if attempt == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }
    None
}

pub fn note_usage(reply: &serde_json::Value, prompt_tokens: &AtomicI64) {
    if let Some(used) = reply.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(serde_json::Value::as_i64) {
        prompt_tokens.fetch_add(used, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Stream the upstream SSE through untouched, appending the harness tail event.
/// `api_id`: when the caller authenticated with an API key, meter this
/// completion against that key (None for logged-in/local callers).
pub async fn stream_chat(
    st: std::sync::Arc<State>,
    body: serde_json::Value,
    auth: Option<String>,
    api_id: Option<String>,
    bill_user: Option<String>,
) -> hyper::Response<crate::body::Chan> {
    let cfg = {
        let guard = st.cfg.lock().expect("cfg lock");
        crate::state::Cfg { base: guard.base.clone(), model: guard.model.clone(), key: guard.key.clone() }
    };
    let key = auth.filter(|a| !a.is_empty()).unwrap_or(cfg.key.clone());
    let mut body = body;
    // Production surfaces serve only the allow-listed models: anything else
    // is a 404, not a silent fuzzy-match onto whatever the GPU happens to
    // hold. Local harnesses (no alias configured) serve everything.
    if let Some(list) = crate::show_models() {
        let m0 = body.get("model").and_then(serde_json::Value::as_str).unwrap_or("");
        let internal = crate::upstream::public_model().map(|(_, i)| i).unwrap_or_default();
        let allowed = list.iter().any(|n| n == m0) || (!internal.is_empty() && m0 == internal);
        if !allowed {
            return json_res_with_status(
                serde_json::json!({"error": {"message": format!("model '{m0}' not available on this endpoint"), "type": "not_found_error"}}),
                404,
            );
        }
    }
    rewrite_public_model(&mut body, &cfg.model);
    let base = match resolve(&cfg.base).await {
        Some(b) => b,
        None => {
            return json_res_with_status(serde_json::json!({"error": "no OpenAI-compatible backend found (upstream points at this server)"}), 502)
        }
    };
    // say where the chat actually goes — misrouted upstreams were undebuggable
    // without this line (cfg.base vs resolved base can differ via resolve())
    eprintln!(
        "[harness] chat -> {base} (cfg.base {}, model {})",
        cfg.base,
        body.get("model").and_then(serde_json::Value::as_str).unwrap_or("?")
    );
    let mut req = client(0).post(format!("{}/chat/completions", base)).json(&body);
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let res = match req.send().await {
        Ok(res) => res,
        Err(_) => return json_res_with_status(serde_json::json!({"error": "upstream spawn failed"}), 502),
    };
    if !res.status().is_success() {
        eprintln!("[harness] chat upstream {base} returned {}", res.status());
    }
    let (tx, rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
    st.active.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let is_stream = body.get("stream").and_then(serde_json::Value::as_bool).unwrap_or(false);
    let st = st.clone();
    tokio::spawn(async move {
        let started = std::time::Instant::now();
        let mut first_ms: f64 = -1.0;
        let mut usage = serde_json::Value::Null;
        let mut acc: Vec<u8> = Vec::new();
        let mut stream = res.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let Ok(chunk) = chunk else { break };
            if first_ms < 0.0 {
                first_ms = started.elapsed().as_secs_f64() * 1000.0;
            }
            // Non-stream bodies are small: keep them for usage extraction and
            // send once at the end so the model echo can carry the public name.
            // (SSE streams carry usage in their chunks via scan_usage.)
            if !is_stream {
                acc.extend_from_slice(&chunk);
                continue;
            }
            scan_usage(&mut usage, &chunk);
            if tx.send(chunk).await.is_err() {
                break;
            }
        }
        if !is_stream {
            let mut out = acc.clone();
            if let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&acc) {
                echo_public_model(&mut v);
                if let Ok(b) = serde_json::to_vec(&mut v) {
                    out = b;
                }
            }
            if tx.send(bytes::Bytes::from(out)).await.is_err() {
                return;
            }
        }
        // Meter this completion against the caller's API key, if any.
        let mut pt = 0u64;
        let mut ct = 0u64;
        {
            let mut u = usage.clone();
            if u.is_null() && !is_stream {
                u = serde_json::from_slice::<serde_json::Value>(&acc)
                    .ok()
                    .and_then(|v| v.get("usage").cloned())
                    .unwrap_or(serde_json::Value::Null);
            }
            pt = u.get("prompt_tokens").and_then(serde_json::Value::as_u64).unwrap_or(0);
            ct = u.get("completion_tokens").and_then(serde_json::Value::as_u64).unwrap_or(0);
            if let Some(kid) = api_id {
                st.api_keys.record_usage(&kid, pt, ct);
            }
        }
        // Text is billable: charge the session's credit balance at the
        // configured tier (chat or code). Failures never reach here, so a
        // broken upstream response is never charged.
        if let Some(user) = &bill_user {
            if pt + ct > 0 {
                let cost = crate::agent::rates().text_cost(pt, ct);
                if cost > 0.0 {
                    crate::agent::balance_spend(user, cost);
                }
            }
        }
        let detail = serde_json::json!({
            "first_byte_ms": first_ms,
            "total_ms": started.elapsed().as_secs_f64() * 1000.0,
            "usage": usage,
        });
        let _ = tx.send(bytes::Bytes::from(format!("data: {{\"harness\":{}}}\n\n", detail))).await;
        st.active.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    });
    sse_res(rx)
}

/// When the public alias is configured, a response naming the internal model
/// names the public one instead — clients never see the raw engine id.
fn echo_public_model(value: &mut serde_json::Value) {
    let Some((pub_name, internal)) = public_model() else { return };
    let cur = value.get("model").and_then(serde_json::Value::as_str).unwrap_or("");
    if cur == internal {
        value["model"] = serde_json::Value::String(pub_name);
    }
}

/// Keep the last embedded `usage` object seen in an SSE chunk.
fn scan_usage(usage: &mut serde_json::Value, chunk: &[u8]) {
    for line in chunk.split(|b| *b == b'\n') {
        let Some(rest) = line.strip_prefix(b"data: ") else { continue };
        let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(rest) else { continue };
        if let Some(obj) = parsed.get("usage").filter(|u| u.is_object()) {
            *usage = obj.clone();
        }
    }
}

fn json_res_with_status(value: serde_json::Value, status: u16) -> hyper::Response<crate::body::Chan> {
    crate::state::with_status(value, status)
}

#[cfg(test)]
mod tests {
    use super::*;

    // SELF_PORT is a global; serialize the tests that mutate it.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn with_port(port: u16, f: impl FnOnce()) {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_self_port(port);
        f();
        set_self_port(0);
    }

    #[test]
    fn same_port_different_ip_is_not_self() {
        // The exact regression: a harness on :8003 must NOT treat a remote
        // engine that also uses :8003 as itself. TEST-NET-3 is never a real
        // interface address, so host_is_local is deterministically false.
        with_port(8003, || {
            assert!(!is_self("http://203.0.113.7:8003/v1"));
            assert!(!is_self("http://198.51.100.9:8003/v1"));
        });
    }

    #[test]
    fn same_port_loopback_is_self() {
        with_port(8003, || {
            assert!(is_self("http://127.0.0.1:8003/v1"));
            assert!(is_self("http://localhost:8003/v1"));
        });
    }

    #[test]
    fn different_port_is_not_self() {
        with_port(2020, || {
            // proxy on :2020, engine on :8003 -> forward, not a loop
            assert!(!is_self("http://127.0.0.1:8003/v1"));
        });
        with_port(8003, || {
            assert!(!is_self("http://127.0.0.1:9999/v1"));
        });
    }

    #[test]
    fn remote_ip_any_port_is_not_self() {
        with_port(8003, || {
            assert!(!is_self("http://203.0.113.7:9999/v1"));
        });
    }
}
