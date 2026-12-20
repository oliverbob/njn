//! Shared server state and response helpers.
use std::sync::Arc;

use bytes::Bytes;
use hyper::Response;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::body::{one_shot, Chan};

#[derive(Clone)]
pub struct Cfg {
    pub base: String,
    pub model: String,
    pub key: String,
}

pub struct State {
    pub cfg: std::sync::Mutex<Cfg>,
    /// login sessions + admin settings (LIVE mode); see auth.rs
    pub auth: Arc<crate::auth::Auth>,
    /// single-use registration invites; see invites.rs
    pub invites: Arc<crate::invites::InviteStore>,
    /// API keys + their metering; see apikeys.rs
    pub api_keys: Arc<crate::apikeys::ApiKeyStore>,
    /// current agent workspace; the live terminal spawns shells here
    pub workspace: std::sync::Mutex<Option<std::path::PathBuf>>,
    /// port of the WebSocket terminal listener
    pub ws_port: u16,
    pub active: std::sync::atomic::AtomicI64,
    pub prompt_tokens: std::sync::atomic::AtomicI64,
    pub own_ips: Vec<String>,
    pub port: u16,
}

pub type Shared = Arc<State>;

pub fn json_res(value: Value) -> Response<Chan> {
    with_status(value, 200)
}

pub fn with_status(value: Value, status: u16) -> Response<Chan> {
    Response::builder()
        .status(status_code(status))
        .header("content-type", "application/json")
        .body(one_shot(value.to_string()))
        .expect("static response")
}

fn status_code(status: u16) -> hyper::StatusCode {
    hyper::StatusCode::from_u16(status).unwrap_or(hyper::StatusCode::INTERNAL_SERVER_ERROR)
}

pub fn sse_res(rx: mpsc::Receiver<Bytes>) -> Response<Chan> {
    Response::builder()
        .header("cache-control", "no-cache")
        .header("content-type", "text/event-stream")
        .body(Chan::new(rx))
        .expect("static response")
}
