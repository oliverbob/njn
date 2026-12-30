//! Shared runtime state: tunnel registry, event log, request ring buffer.
//! The engine writes to it; the admin dashboard reads from it.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::sync::mpsc;

pub const MAX_EVENTS: usize = 300;
pub const MAX_REQUESTS: usize = 500;

/// Commands the dashboard can send to the engine.
#[derive(Debug, Clone)]
pub enum ControlCommand {
    Reconnect,
    /// Live-add a tunnel (Self-expose / dashboard "Create Website Tunnel"):
    /// register `subdomain` -> `local`, optionally carrying an account key
    /// (published as `ginto_key` proxy metadata) and a display label.
    AddTunnel {
        subdomain: String,
        local: String,
        key: Option<String>,
        label: Option<String>,
    },
    /// Live-remove a tunnel: unregister `subdomain` on the server and drop it
    /// from the local set.
    RemoveTunnel { subdomain: String },
    /// Enable/disable a tunnel (dashboard start/stop). Persists the `enabled`
    /// flag and registers/unregisters it live.
    SetTunnelEnabled { subdomain: String, enabled: bool },
    /// Point a tunnel at a new local address (dashboard edit). Persists and
    /// re-registers live.
    UpdateTunnel { subdomain: String, local: String },
    /// Re-register a tunnel live (dashboard restart): drop + re-send NewProxy.
    RestartTunnel { subdomain: String },
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Event {
    pub ts: i64,
    pub level: String,
    pub msg: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReqRecord {
    pub ts: i64,
    pub tunnel: String,
    pub method: String,
    pub target: String,
    pub status: u16,
    pub duration_ms: u64,
    pub req_bytes: u64,
    pub resp_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TunnelState {
    pub name: String,
    pub subdomain: String,
    pub local: String,
    /// Human-friendly name from "Create Website Tunnel" (empty when none).
    pub label: String,
    pub registered: bool,
    /// Whether the tunnel is enabled (dashboard start/stop). false = stopped:
    /// still listed, but not registered with the server.
    pub enabled: bool,
    pub requests: u64,
    pub req_bytes: u64,
    pub resp_bytes: u64,
    pub last_error: String,
    pub last_request_at: i64,
}

#[derive(Debug, Default)]
struct Inner {
    connected: bool,
    run_id: String,
    reconnects: u64,
    last_error: String,
    tunnels: HashMap<String, TunnelState>,
    events: VecDeque<Event>,
    requests: VecDeque<ReqRecord>,
}

pub struct SharedState {
    inner: Mutex<Inner>,
    started_secs: i64,
    control_tx: mpsc::UnboundedSender<ControlCommand>,
    server: String,
    /// Public hostname suffix tunnels are reachable under (from config).
    /// Empty falls back to the host part of `server`.
    domain: String,
}

impl SharedState {
    pub fn new(
        tunnels: &[crate::config::TunnelConfig],
        control_tx: mpsc::UnboundedSender<ControlCommand>,
        server: String,
        domain: String,
    ) -> Self {
        let mut map = HashMap::new();
        for t in tunnels {
            // Include disabled tunnels too: the dashboard lists stopped tunnels
            // (greyed, with a Start action) instead of hiding them.
            let name = t.proxy_name();
            map.insert(
                name.clone(),
                TunnelState {
                    label: t.label.clone().unwrap_or_default(),
                    name,
                    subdomain: t.subdomain.clone(),
                    local: t.local.clone(),
                    registered: false,
                    enabled: t.enabled,
                    requests: 0,
                    req_bytes: 0,
                    resp_bytes: 0,
                    last_error: String::new(),
                    last_request_at: 0,
                },
            );
        }
        Self {
            inner: Mutex::new(Inner {
                tunnels: map,
                ..Default::default()
            }),
            started_secs: now(),
            control_tx,
            server,
            domain,
        }
    }

    /// Hand a command to the engine (dashboard "reconnect" button etc.).
    pub fn send_control(&self, cmd: ControlCommand) {
        let _ = self.control_tx.send(cmd);
    }

    /// Log an event: shown in the dashboard and echoed to stdout (run.sh log).
    pub fn log(&self, level: &str, msg: impl AsRef<str>) {
        let msg = msg.as_ref();
        eprintln!("[{level}] {msg}");
        crate::db::insert_event(now(), level, msg);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.events.push_front(Event {
            ts: now(),
            level: level.to_string(),
            msg: msg.to_string(),
        });
        inner.events.truncate(MAX_EVENTS);
    }

    pub fn set_connected(&self, connected: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.connected = connected;
        if !connected {
            inner.run_id.clear();
        }
    }

    pub fn set_run_id(&self, run_id: String) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.run_id = run_id;
    }

    pub fn note_reconnect(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reconnects += 1;
    }

    pub fn set_last_error(&self, err: String) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.last_error = err;
    }

    /// Track a tunnel added live (Self-expose / dashboard create), so the
    /// dashboard sees it without a restart.
    pub fn add_tunnel_state(&self, name: &str, subdomain: &str, local: &str, label: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.tunnels.insert(
            name.to_string(),
            TunnelState {
                name: name.to_string(),
                subdomain: subdomain.to_string(),
                local: local.to_string(),
                label: label.to_string(),
                registered: false,
                enabled: true,
                requests: 0,
                req_bytes: 0,
                resp_bytes: 0,
                last_error: String::new(),
                last_request_at: 0,
            },
        );
    }

    /// Flip a tunnel's enabled flag (dashboard start/stop). The entry stays
    /// listed either way; `enabled=false` renders as "stopped".
    pub fn set_tunnel_enabled(&self, name: &str, enabled: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = inner.tunnels.get_mut(name) {
            t.enabled = enabled;
            if !enabled {
                t.registered = false;
            }
        }
    }

    /// Forget a tunnel removed live (dashboard delete / cleanup).
    pub fn remove_tunnel_state(&self, name: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.tunnels.remove(name);
    }

    pub fn mark_registered(&self, proxy_name: &str, error: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = inner.tunnels.get_mut(proxy_name) {
            t.registered = error.is_empty();
            t.last_error = error.to_string();
        }
    }

    pub fn mark_unregistered(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for t in inner.tunnels.values_mut() {
            t.registered = false;
        }
    }

    /// Record one completed tunneled HTTP exchange.
    pub fn record_request(&self, rec: ReqRecord, proxy_name: &str) {
        let (ts, req_bytes, resp_bytes) = (rec.ts, rec.req_bytes, rec.resp_bytes);
        crate::db::insert_request(
            ts,
            proxy_name,
            &rec.method,
            &rec.target,
            rec.status,
            rec.duration_ms,
            req_bytes,
            resp_bytes,
        );
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.requests.push_front(rec);
        inner.requests.truncate(MAX_REQUESTS);
        if let Some(t) = inner.tunnels.get_mut(proxy_name) {
            t.requests += 1;
            t.req_bytes += req_bytes;
            t.resp_bytes += resp_bytes;
            t.last_request_at = ts;
        }
    }

    /// Full snapshot for the dashboard API.
    pub fn snapshot(&self) -> serde_json::Value {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let server = self.server.clone();
        let mut tunnels: Vec<_> = inner.tunnels.values().cloned().collect();
        tunnels.sort_by(|a, b| a.name.cmp(&b.name));
        serde_json::json!({
            "server": server,
            "domain": if self.domain.is_empty() { domain_of(&server) } else { self.domain.clone() },
            "connected": inner.connected,
            "run_id": inner.run_id,
            "reconnects": inner.reconnects,
            "uptime_secs": now() - self.started_secs,
            "last_error": inner.last_error,
            "tunnels": tunnels,
            "events": inner.events.iter().take(60).collect::<Vec<_>>(),
            "requests": inner.requests.iter().take(120).collect::<Vec<_>>(),
        })
    }
}

/// "host:port" -> "host" (the frps vhost domain for link display).
fn domain_of(server: &str) -> String {
    server.rsplit_once(':').map(|(h, _)| h.to_string()).unwrap_or_else(|| server.to_string())
}

pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unbounded_tx() -> mpsc::UnboundedSender<ControlCommand> {
        let (tx, _rx) = mpsc::unbounded_channel();
        tx
    }

    #[test]
    fn records_and_snapshots() {
        #[derive(serde::Deserialize)]
        struct Wrap {
            tunnels: Vec<crate::config::TunnelConfig>,
        }
        let w: Wrap = toml::from_str(
            r#"
[[tunnels]]
subdomain = "sophia"
local = "127.0.0.1:2020"
"#,
        )
        .unwrap();
        let state = SharedState::new(&w.tunnels, unbounded_tx(), "example.com:7000".into(), String::new());
        state.mark_registered("sophia-http", "");
        state.record_request(
            ReqRecord {
                ts: now(),
                tunnel: "sophia".into(),
                method: "GET".into(),
                target: "/".into(),
                status: 200,
                duration_ms: 5,
                req_bytes: 100,
                resp_bytes: 200,
            },
            "sophia-http",
        );
        let snap = state.snapshot();
        assert_eq!(snap["tunnels"][0]["registered"], true);
        assert_eq!(snap["tunnels"][0]["requests"], 1);
        assert_eq!(snap["requests"][0]["status"], 200);
    }
}