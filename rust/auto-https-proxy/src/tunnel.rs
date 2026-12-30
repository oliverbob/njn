//! frp-style reverse tunnels over WebSocket.
//!
//! An agent dials the proxy's `/_tunnel/agent` endpoint, registers one or
//! more tunnel names with a shared token, and the proxy routes external
//! requests for `/t/<name>/...` through the agent to its local service.
//!
//! Frame protocol over the WebSocket:
//! - agent -> proxy, text:   `{"type":"register","name":"...","token":"..."}`
//! - agent -> proxy, text:   `{"type":"eof","channel":N}`
//! - agent -> proxy, binary: `[u64 BE channel id][payload...]`
//! - proxy -> agent, text:   `{"type":"registered","name":"..."}`
//! - proxy -> agent, text:   `{"type":"open","channel":N}`
//! - proxy -> agent, text:   `{"type":"close","channel":N}`

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::sync::mpsc;

/// Proxy -> agent control messages.
pub enum ToAgent {
    Open { channel: u64 },
    Data { channel: u64, bytes: Vec<u8> },
    Close { channel: u64 },
}

/// One registered tunnel: control sender + per-channel data receivers.
pub struct TunnelHandle {
    pub control: mpsc::UnboundedSender<ToAgent>,
    channels: Mutex<HashMap<u64, mpsc::UnboundedSender<Vec<u8>>>>,
}

impl TunnelHandle {
    fn new(control: mpsc::UnboundedSender<ToAgent>) -> Self {
        Self {
            control,
            channels: Mutex::new(HashMap::new()),
        }
    }

    /// Register interest in `channel`; returns the data receiver.
    pub fn open_channel(&self, channel: u64) -> mpsc::UnboundedReceiver<Vec<u8>> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.channels.lock().unwrap_or_else(|e| e.into_inner()).insert(channel, tx);
        rx
    }

    pub fn remove_channel(&self, channel: u64) {
        self.channels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&channel);
    }

    /// Feed one binary payload to the channel it belongs to. Returns false
    /// when no receiver exists for the channel (stale frame).
    pub fn feed(&self, channel: u64, payload: Vec<u8>) -> bool {
        let guard = self.channels.lock().unwrap_or_else(|e| e.into_inner());
        match guard.get(&channel) {
            Some(tx) => tx.send(payload).is_ok(),
            None => false,
        }
    }
}

/// Name -> tunnel registry, shared by the HTTP handler and agent sockets.
#[derive(Default)]
pub struct TunnelRegistry {
    tunnels: Mutex<HashMap<String, Arc<TunnelHandle>>>,
    next_channel: AtomicU64,
}

impl TunnelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, name: &str, handle: Arc<TunnelHandle>) {
        self.tunnels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), handle);
    }

    pub fn unregister(&self, name: &str) {
        self.tunnels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
    }

    pub fn get(&self, name: &str) -> Option<Arc<TunnelHandle>> {
        self.tunnels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    pub fn next_channel(&self) -> u64 {
        self.next_channel.fetch_add(1, Ordering::Relaxed)
    }
}
/// Run one agent WebSocket: validate registration, then bridge control
/// messages and binary data for the lifetime of the connection.
pub async fn run_agent_socket(
    mut ws: tokio_tungstenite::WebSocketStream<hyper_util::rt::TokioIo<hyper::upgrade::Upgraded>>,
    registry: std::sync::Arc<TunnelRegistry>,
    token: &str,
) {
    use futures::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    // First text frame must be the registration.
    let first = match ws.next().await {
        Some(Ok(tokio_tungstenite::tungstenite::Message::Text(t))) => t,
        _ => return,
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&first) else {
        return;
    };
    let name: String = parsed.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_default();
    let got_token = parsed.get("token").and_then(|v| v.as_str()).unwrap_or("");
    if name.is_empty() || got_token != token || token.is_empty() {
        tracing::warn!(name, "tunnel registration rejected");
        return;
    }

    let (control_tx, mut control_rx) = mpsc::unbounded_channel::<ToAgent>();
    let handle = Arc::new(TunnelHandle::new(control_tx));
    registry.register(&name, handle.clone());
    tracing::info!(name, "tunnel registered");

    let _ = ws
        .send(Message::Text(
            serde_json::json!({"type": "registered", "name": name}).to_string().into(),
        ))
        .await;

    // Control drain task: proxy-side Open/Close -> WebSocket text frames.
    let (mut ws_tx, mut ws_rx) = ws.split();
    let drain = tokio::spawn(async move {
        while let Some(msg) = control_rx.recv().await {
            let result = match msg {
                ToAgent::Open { channel } => ws_tx
                    .send(Message::Text(
                        serde_json::json!({"type": "open", "channel": channel})
                            .to_string()
                            .into(),
                    ))
                    .await,
                ToAgent::Data { channel, bytes } => {
                    let mut frame = Vec::with_capacity(bytes.len() + 8);
                    frame.extend_from_slice(&channel.to_be_bytes());
                    frame.extend_from_slice(&bytes);
                    ws_tx.send(Message::Binary(frame.into())).await
                }
                ToAgent::Close { channel } => ws_tx
                    .send(Message::Text(
                        serde_json::json!({"type": "close", "channel": channel})
                            .to_string()
                            .into(),
                    ))
                    .await,
            };
            if result.is_err() {
                break;
            }
        }
    });

    // Read loop: binary frames feed channels; text frames are EOF notices.
    tracing::debug!("tunnel read loop started");
    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Binary(bytes) => {
                if bytes.len() < 8 {
                    continue;
                }
                let (head, payload) = bytes.split_at(8);
                let channel = u64::from_be_bytes(head.try_into().unwrap_or([0; 8]));
                handle.feed(channel, payload.to_vec());
            }
            Message::Text(text) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    if v.get("type").and_then(|t| t.as_str()) == Some("eof") {
                        if let Some(ch) = v.get("channel").and_then(|c| c.as_u64()) {
                            handle.remove_channel(ch);
                        }
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    registry.unregister(&name);
    tracing::info!(name, "tunnel unregistered");
    drain.abort();
}

/// Handle an external request routed through a tunnel: `/t/<name>/...`.
///
/// v1 buffers the whole response (the request is sent with
/// `Connection: close`, so the local service closes after answering).
/// Streaming is a later optimization.
pub async fn handle_tunnel_request(
    registry: &TunnelRegistry,
    name: &str,
    path: &str,
    req: http::Request<hyper::body::Incoming>,
) -> Result<http::Response<crate::proxy::ProxyBody>, crate::proxy::BoxError> {
    use http_body_util::BodyExt;

    let Some(handle) = registry.get(name) else {
        tracing::debug!(name, "tunnel request: no such tunnel");
        return Err(format!("no tunnel named '{name}'").into());
    };
    tracing::debug!(name, "tunnel request: forwarding");
    let channel = registry.next_channel();
    let mut rx = handle.open_channel(channel);

    let (parts, body) = req.into_parts();
    let body_bytes = body
        .collect()
        .await
        .map_err(|e| -> crate::proxy::BoxError { e.into() })?
        .to_bytes();

    let target = if path.is_empty() { "/" } else { path };
    let mut raw = format!("{} {} HTTP/1.1\r\n", parts.method, target);
    for (k, v) in parts.headers.iter() {
        if let Ok(v) = v.to_str() {
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    raw.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    ));
    let mut request_bytes = raw.into_bytes();
    request_bytes.extend_from_slice(&body_bytes);

    handle
        .control
        .send(ToAgent::Open { channel })
        .map_err(|_| -> crate::proxy::BoxError { "tunnel is gone".into() })?;
    handle
        .control
        .send(ToAgent::Data {
            channel,
            bytes: request_bytes,
        })
        .map_err(|_| -> crate::proxy::BoxError { "tunnel is gone".into() })?;

    // Collect the response until the agent signals eof (channel drop) or
    // the deadline passes.
    let mut response = Vec::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Some(chunk)) => response.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(_) => break, // timeout
        }
    }

    if response.is_empty() {
        return Err("tunnel closed without a response".into());
    }

    // Parse status line + headers; body is whatever follows.
    let split = response.windows(4).position(|w| w == b"\r\n\r\n");
    let (head, body) = match split {
        Some(p) => (
            String::from_utf8_lossy(&response[..p]).to_string(),
            response[p + 4..].to_vec(),
        ),
        None => (String::from_utf8_lossy(&response).to_string(), Vec::new()),
    };
    let status_line = head.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);
    let mut headers = http::HeaderMap::new();
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if let (Ok(name), Ok(value)) = (
                k.trim().parse::<http::header::HeaderName>(),
                http::HeaderValue::from_str(v.trim()),
            ) {
                headers.append(name, value);
            }
        }
    }

    let mut resp = http::Response::new(crate::proxy::ProxyBody::Static(
        crate::proxy::OnceBody::new(body.into()),
    ));
    *resp.status_mut() = http::StatusCode::from_u16(status).unwrap_or(http::StatusCode::BAD_GATEWAY);
    *resp.headers_mut() = headers;
    Ok(resp)
}