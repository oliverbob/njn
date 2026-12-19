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

/// Buffered chat completion with one retry, mirroring `chat_once_with`.
pub async fn chat_once(base: &str, key: &str, body: &serde_json::Value, prompt_tokens: &AtomicI64) -> Option<serde_json::Value> {
    for attempt in 0..2 {
        let mut req = client(300).post(format!("{base}/chat/completions")).json(body);
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
        if let Ok(res) = req.send().await {
            if let Ok(value) = res.json::<serde_json::Value>().await {
                if value.is_object() {
                    note_usage(&value, prompt_tokens);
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
pub async fn stream_chat(st: std::sync::Arc<State>, body: serde_json::Value, auth: Option<String>) -> hyper::Response<crate::body::Chan> {
    let cfg = {
        let guard = st.cfg.lock().expect("cfg lock");
        crate::state::Cfg { base: guard.base.clone(), model: guard.model.clone(), key: guard.key.clone() }
    };
    let key = auth.filter(|a| !a.is_empty()).unwrap_or(cfg.key.clone());
    let mut req = client(0).post(format!("{}/chat/completions", cfg.base)).json(&body);
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let res = match req.send().await {
        Ok(res) => res,
        Err(_) => return json_res_with_status(serde_json::json!({"error": "upstream spawn failed"}), 502),
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);
    st.active.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let st = st.clone();
    tokio::spawn(async move {
        let started = std::time::Instant::now();
        let mut first_ms: f64 = -1.0;
        let mut usage = serde_json::Value::Null;
        let mut stream = res.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let Ok(chunk) = chunk else { break };
            if first_ms < 0.0 {
                first_ms = started.elapsed().as_secs_f64() * 1000.0;
            }
            scan_usage(&mut usage, &chunk);
            if tx.send(chunk).await.is_err() {
                break;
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
