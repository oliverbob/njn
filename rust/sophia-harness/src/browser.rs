//! The `browser` tool: drive a headless Chromium over CDP so the agent can see
//! and act on a real page.
//!
//! By default the tool owns its own headless chromium (dedicated profile,
//! ephemeral debug port). Setting SOPHIA_BROWSER_CDP_URL attaches to an
//! existing browser instead; attached sessions enforce an origin allowlist
//! (SOPHIA_BROWSER_ALLOW, default 127.0.0.1 + localhost) on `open`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc, oneshot, Mutex};
use tokio_tungstenite::tungstenite as tungstenite_msg;
use tokio_tungstenite::connect_async;

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const CONSOLE_CAP: usize = 200;
const CALL_TIMEOUT_S: u64 = 30;

/// Screencast frames fan out from the CDP reader to every /v1/browser/stream
/// subscriber; lagging receivers simply skip frames.
static FRAME_TX: std::sync::OnceLock<broadcast::Sender<String>> = std::sync::OnceLock::new();

fn frame_tx() -> &'static broadcast::Sender<String> {
    FRAME_TX.get_or_init(|| broadcast::channel(64).0)
}

pub fn subscribe_frames() -> broadcast::Receiver<String> {
    frame_tx().subscribe()
}

static SESSION: std::sync::OnceLock<tokio::sync::Mutex<Option<Session>>> = std::sync::OnceLock::new();
static ACK_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn session_mutex() -> &'static tokio::sync::Mutex<Option<Session>> {
    SESSION.get_or_init(Default::default)
}

struct Session {
    tx: mpsc::UnboundedSender<String>,
    console: Arc<Mutex<Vec<String>>>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    http_base: String,
    child: Option<tokio::process::Child>,
    attached: bool,
}

impl Session {
    async fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);
        let msg = json!({"id": id, "method": method, "params": params}).to_string();
        if self.tx.send(msg).is_err() {
            return Err("cdp connection closed".into());
        }
        match tokio::time::timeout(Duration::from_secs(CALL_TIMEOUT_S), rx).await {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(_)) => Err("cdp response channel closed".into()),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                Err(format!("cdp timeout after {}s on {method}", CALL_TIMEOUT_S))
            }
        }
    }

    async fn eval(&mut self, expr: &str) -> Result<Value, String> {
        let v = self
            .call("Runtime.evaluate", json!({"expression": expr, "returnByValue": true, "awaitPromise": true}))
            .await?;
        if let Some(ex) = v.get("exceptionDetails") {
            let text = ex.get("text").and_then(Value::as_str).unwrap_or("exception");
            return Err(format!("js error: {text}"));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }
}

/// Pull a screencast frame out of a CDP event; returns (broadcast payload,
/// ack sessionId). Non-screencast events yield None.
fn screencast_payload(text: &str) -> Option<(String, String)> {
    let obj: Value = serde_json::from_str(text).ok()?;
    if obj_method(&obj) != Some("Page.screencastFrame") {
        return None;
    }
    let params = obj.get("params")?;
    let meta = params.get("metadata");
    let payload = json!({
        "frame": params.get("data").and_then(Value::as_str).unwrap_or(""),
        "width": meta.and_then(|m| m.get("width")).and_then(Value::as_u64).unwrap_or(0),
        "height": meta.and_then(|m| m.get("height")).and_then(Value::as_u64).unwrap_or(0),
    })
    .to_string();
    Some((payload, params.get("sessionId")?.to_string()))
}

fn obj_method(obj: &Value) -> Option<&str> {
    obj.get("method").and_then(Value::as_str)
}

/// Reader task: owns the websocket, pumps events into the console buffer and
/// resolves pending requests; outgoing messages arrive over `rx`.
async fn pump(
    mut ws: Ws,
    mut rx: mpsc::UnboundedReceiver<String>,
    console: Arc<Mutex<Vec<String>>>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    frames: broadcast::Sender<String>,
) {
    loop {
        tokio::select! {
            incoming = ws.next() => {
                let Some(Ok(msg)) = incoming else { break };
                if let tungstenite_msg::Message::Text(text) = msg {
                    if let Some((payload, sid)) = screencast_payload(&text) {
                        eprintln!("[dbg] pump broadcast receivers={}", frames.receiver_count());
                        let _ = frames.send(payload);
                        // chromium stops pushing frames until each one is acked
                        let ack = json!({"id": ACK_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                                         "method": "Page.screencastFrameAck",
                                         "params": {"sessionId": sid}}).to_string();
                        if ws.send(tungstenite_msg::Message::Text(ack.into())).await.is_err() { break }
                    }
                    dispatch_event(&text, &console, &pending).await;
                } else if let tungstenite_msg::Message::Close(_) = msg {
                    break;
                } else if let tungstenite_msg::Message::Close(_) = msg {
                    break;
                }
            }
            out = rx.recv() => {
                let Some(out) = out else { break };
                if ws.send(tungstenite_msg::Message::Text(out.into())).await.is_err() { break }
            }
        }
    }
    let mut p = pending.lock().await;
    for (_, tx) in p.drain() {
        let _ = tx.send(Value::Null);
    }
}

async fn dispatch_event(text: &str, console: &Arc<Mutex<Vec<String>>>, pending: &Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>) {
    let Ok(obj) = serde_json::from_str::<Value>(text) else { return };
    if let Some(id) = obj.get("id").and_then(Value::as_u64) {
        if let Some(tx) = pending.lock().await.remove(&id) {
            let _ = tx.send(obj.get("result").cloned().unwrap_or(Value::Null));
        }
        return;
    }
    let line = match obj.get("method").and_then(Value::as_str) {
        Some("Runtime.consoleAPICalled") => {
            let args = obj["params"]["args"].as_array().map(|a| {
                a.iter().map(|v| v.get("value").cloned().unwrap_or_else(|| v.clone())).collect::<Vec<_>>()
            }).unwrap_or_default();
            Some(format!("console: {}", args.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")))
        }
        Some("Runtime.exceptionThrown") => {
            let d = obj["params"]["exceptionDetails"].to_string();
            Some(format!("page error: {}", d.chars().take(300).collect::<String>()))
        }
        Some("Log.entryAdded") => {
            let e = &obj["params"]["entry"];
            Some(format!("{}: {}", e.get("level").and_then(Value::as_str).unwrap_or("log"), e.get("text").and_then(Value::as_str).unwrap_or("")))
        }
        _ => None,
    };
    if let Some(line) = line {
        let mut buf = console.lock().await;
        if buf.len() >= CONSOLE_CAP {
            buf.remove(0);
        }
        buf.push(line);
    }
}

fn chromium_bin() -> Option<PathBuf> {
    if let Ok(bin) = std::env::var("SOPHIA_BROWSER_BIN") {
        if !bin.is_empty() {
            return Some(PathBuf::from(bin));
        }
    }
    ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"]
        .into_iter()
        .find_map(|name| {
            std::env::var("PATH").ok()?.split(':').map(|dir| Path::new(dir).join(name))
                .find(|p| p.is_file())
        })
}

/// The sophia-agent extension baked into the managed browser.
fn extension_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SOPHIA_BROWSER_EXT") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    ["automations/sophia-agent", "../automations/sophia-agent"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.join("manifest.json").is_file())
}

static WAKE_URL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Harness port for the wake page (set from main once args are parsed).
pub fn set_port(port: u16) {
    let _ = WAKE_URL.set(format!("http://127.0.0.1:{port}/v1/browser/wake"));
}

fn wake_url() -> &'static str {
    WAKE_URL.get().map(String::as_str).unwrap_or("http://127.0.0.1:2020/v1/browser/wake")
}

async fn session_base() -> Option<String> {
    session_mutex().lock().await.as_ref().map(|s| s.http_base.clone())
}

/// The bridge worker, if loaded and at the protocol we speak.
async fn bridge_ready() -> bool {
    let Some(base) = session_base().await else { return false };
    let Some(ws) = sw_target(&base).await else { return false };
    matches!(eval_on_sw(&ws, "__AGENT_PROTO").await, Ok(ref v) if v_is(v, 2))
}

fn v_is(v: &Value, want: i64) -> bool {
    v.get("value").and_then(Value::as_i64) == Some(want)
}

async fn sw_target(base: &str) -> Option<String> {
    devtools_list(base).await.into_iter()
        .find(|t| t.get("type").and_then(Value::as_str) == Some("service_worker")
                  && t_url(t).ends_with("/sophia-agent-sw.js"))
        .and_then(|t| page_ws(&t))
}

/// Evaluate a constant on the bridge worker; returns its result.value.
async fn eval_on_sw(ws_url: &str, expr: &str) -> Result<Value, String> {
    let (mut ws, _) = tokio::time::timeout(Duration::from_secs(5), connect_async(ws_url))
        .await.map_err(|_| "sw connect timeout")?
        .map_err(|e| format!("sw connect: {e}"))?;
    let req = json!({"id": 1, "method": "Runtime.evaluate", "params": {
        "expression": expr, "returnByValue": true}}).to_string();
    ws.send(tungstenite_msg::Message::Text(req.into())).await.map_err(|e| e.to_string())?;
    for _ in 0..20 {
        let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await.map_err(|_| "sw evaluate timeout")?
            .ok_or("sw stream ended")?
            .map_err(|e| format!("sw recv: {e}"))?;
        let tungstenite_msg::Message::Text(text) = msg else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
        if v.get("id").and_then(Value::as_u64) == Some(1) {
            let res = v.get("result").cloned().unwrap_or(Value::Null);
            return Ok(res.get("result").cloned().unwrap_or(Value::Null));
        }
    }
    Err("sw did not answer".into())
}

/// Force-install the bridge: drop the browser and bring up a fresh one with
/// the extension baked in, on a page the content script matches.
pub async fn force_install() -> Result<(), String> {
    drop_session().await;
    ensure().await?;
    let _base = session_base().await.ok_or("no session after relaunch")?;
    {
        let mut g = session_mutex().lock().await;
        if let Some(s) = g.as_mut() {
            let _ = s.call("Page.navigate", json!({"url": wake_url()})).await;
        }
    }
    for _ in 0..25 {
        if bridge_ready().await {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    Err("sophia-agent bridge did not come up".into())
}

/* ---- install permission gate ---- */

struct Pending {
    reason: String,
    reply: Option<oneshot::Sender<bool>>,
}

static PENDING: Mutex<Option<Pending>> = Mutex::const_new(None);

pub async fn install_status() -> Value {
    let guard = PENDING.lock().await;
    match &*guard {
        Some(p) => json!({"pending": true, "reason": p.reason}),
        None => json!({"pending": false}),
    }
}

pub async fn resolve_install(approve: bool) -> Value {
    let mut guard = PENDING.lock().await;
    match guard.as_mut().and_then(|p| p.reply.take()) {
        Some(tx) => {
            let _ = tx.send(approve);
            json!({"ok": true, "approved": approve})
        }
        None => json!({"ok": false, "error": "no install request pending"}),
    }
}

/// Gate browser tool calls: if the bridge is not live, ask the user before
/// force-installing the extension; deny/timeout aborts the call.
pub async fn ensure_bridge_gated() -> Result<(), String> {
    if bridge_ready().await {
        return Ok(());
    }
    // A dormant worker is not an uninstalled extension: wake it before
    // ever asking the user to reinstall (a reinstall restarts the browser).
    if let Some(base) = session_base().await {
        if wake_bridge(&base).await && bridge_ready().await {
            return Ok(());
        }
    }
    let (tx, rx) = oneshot::channel::<bool>();
    {
        let mut guard = PENDING.lock().await;
        if guard.is_some() {
            return Err("install request already pending".into());
        }
        *guard = Some(Pending {
            reason: "install the sophia-agent extension into the managed headless browser?".into(),
            reply: Some(tx),
        });
    }
    let approved = match tokio::time::timeout(Duration::from_secs(120), rx).await {
        Ok(Ok(v)) => v,
        Ok(Err(_)) | Err(_) => false,
    };
    let mut guard = PENDING.lock().await;
    *guard = None;
    drop(guard);
    if !approved {
        return Err("extension install not approved (denied or timed out)".into());
    }
    force_install().await
}

async fn drop_session() {
    let mut g = session_mutex().lock().await;
    if let Some(mut s) = g.take() {
        if let Some(mut c) = s.child.take() {
            let _ = c.start_kill();
        }
    }
}

/// Call the extension's service worker over CDP: __handleAgentOp(payload).
/// The frame list from an `agent_call({"op":"frames"})` result.
fn fv_frames(v: &Value) -> Vec<Value> {
    v.pointer("/value/frames").and_then(Value::as_array).cloned().unwrap_or_default()
}

/// The text carried by an `exec` result (`{ok, value, frame}`).
fn ev_value(v: &Value) -> String {
    v.pointer("/value/value").and_then(Value::as_str).unwrap_or("").to_string()
}

/// MV3 service workers idle out (~30s) and only a document load wakes them.
/// Open the wake page in a throwaway tab — its content script registers the
/// frame and starts the worker — then close the tab. True once the worker
/// target shows up.
async fn wake_bridge(base: &str) -> bool {
    let created = client_get_json(base, &format!("/json/new?{}", wake_url()), true).await;
    let tid = created
        .as_ref()
        .and_then(|v| v.get("id").and_then(Value::as_str))
        .map(str::to_string);
    let mut up = false;
    for _ in 0..12 {
        tokio::time::sleep(Duration::from_millis(400)).await;
        let list = devtools_list(base).await;
        if list_has_sw(&list) {
            up = true;
            break;
        }
    }
    if let Some(id) = tid {
        let _ = client_get_json(base, &format!("/json/close/{id}"), false).await;
    }
    up
}

fn list_has_sw(list: &[Value]) -> bool {
    list.iter().any(|t| {
        t.get("type").and_then(Value::as_str) == Some("service_worker")
            && t_url(t).ends_with("/sophia-agent-sw.js")
    })
}

async fn agent_call(base: &str, payload: &Value) -> Result<Value, String> {
    let mut list = devtools_list(base).await;
    if !list_has_sw(&list) {
        wake_bridge(base).await;
        list = devtools_list(base).await;
    }
    let ws_url = list.iter()
        .find(|t| {
            t.get("type").and_then(Value::as_str) == Some("service_worker")
                && t_url(t).ends_with("/sophia-agent-sw.js")
        })
        .and_then(page_ws)
        .ok_or("sophia-agent bridge not awake yet (open a page first: its content script starts the worker)")?;
    let (mut ws, _) = tokio::time::timeout(Duration::from_secs(5), connect_async(ws_url))
        .await.map_err(|_| "sw connect timeout")?
        .map_err(|e| format!("sw connect: {e}"))?;
    let req = json!({"id": 1, "method": "Runtime.evaluate", "params": {
        "expression": format!("__handleAgentOp({payload})"),
        "returnByValue": true, "awaitPromise": true,
    }}).to_string();
    ws.send(tungstenite_msg::Message::Text(req.into())).await.map_err(|e| format!("sw send: {e}"))?;
    for _ in 0..50 {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await.map_err(|_| "sw evaluate timeout")?
            .ok_or("sw stream ended")?
            .map_err(|e| format!("sw recv: {e}"))?;
        let tungstenite_msg::Message::Text(text) = msg else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
        if v.get("id").and_then(Value::as_u64) == Some(1) {
            let res = v.get("result").cloned().unwrap_or(Value::Null);
            if let Some(ex) = res.get("exceptionDetails") {
                return Err(format!("sw exception: {}", ex.get("text").and_then(Value::as_str).unwrap_or("?")));
            }
            return Ok(res.get("result").cloned().unwrap_or(res));
        }
    }
    Err("service worker did not answer".into())
}


async fn launch() -> Result<Session, String> {
    let bin = chromium_bin().ok_or("no chromium binary found (set SOPHIA_BROWSER_BIN)")?;
    let profile = std::env::var("SOPHIA_BROWSER_PROFILE").unwrap_or_else(|_| "/tmp/sophia-browser-shared".into());
    let _ = std::fs::create_dir_all(&profile);
    // a stale chromium holding this profile aborts launch (SingletonLock);
    // take over: kill only processes bound to our exact profile dir
    for i in 0..50 {
        let holders = profile_holders(&profile);
        if holders.is_empty() {
            break;
        }
        // TERM first; a holder that ignores it (busy session) must not wedge
        // every future launch — escalate to KILL after ~1s.
        for pid in holders {
            let _ = std::process::Command::new("kill")
                .arg(if i >= 10 { "-9" } else { "-TERM" })
                .arg(pid.to_string())
                .status();
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let log_path = Path::new(&profile).join("chromium.log");
    let log_file = std::fs::File::create(&log_path).map_err(|e| format!("create chromium log: {e}"))?;
    // a stale DevToolsActivePort from a previous browser would make launch()
    // adopt the old instance; remove it so appearance means "our child"
    let _ = std::fs::remove_file(Path::new(&profile).join("DevToolsActivePort"));
    let mut argv = vec![
        bin.to_string_lossy().into_owned(),
    ];
    // Headless by default (agents usually have no display); SOPHIA_BROWSER_HEADLESS=0
    // opts into a visible window on the operator's desktop — useful when a human
    // wants to watch (or co-use) the session.
    let headless = std::env::var("SOPHIA_BROWSER_HEADLESS")
        .map(|v| !matches!(v.trim(), "0" | "false" | "no" | "off"))
        .unwrap_or(true);
    if headless {
        argv.push("--headless=new".to_string());
    }
    argv.extend([
        "--no-sandbox".to_string(),
        "--disable-gpu".to_string(),
        "--disable-dev-shm-usage".to_string(),
    ]);
    // bake in the sophia-agent bridge; nothing else may load (distro
    // extensions spawn decoy tabs and hijack target selection)
    match extension_dir().and_then(|d| std::fs::canonicalize(d).ok()).or(extension_dir()) {
        Some(dir) => {
            argv.push(format!("--disable-extensions-except={}", dir.display()));
            argv.push(format!("--load-extension={}", dir.display()));
        }
        None => argv.push("--disable-extensions".to_string()),
    }
    argv.push("--remote-debugging-port=0".to_string());
    // chromium's command line wants --switch=value; a space-separated value
    // would land as a second positional "target" and headless refuses that.
    argv.push(format!("--user-data-dir={profile}"));
    argv.push("about:blank".to_string());
    let mut child = tokio::process::Command::new(&bin)
        .args(&argv[1..])
        .stdout(log_file.try_clone().map_err(|e| e.to_string())?)
        .stderr(log_file)
        .spawn()
        .map_err(|e| format!("spawn chromium: {e}"))?;
    // The debug port is ephemeral; chromium writes it into the profile dir.
    let mut port = String::new();
    for _ in 0..100 {
        if let Some(status) = child.try_wait().map_err(|e| format!("chromium died: {e}"))? {
            return Err(format!("chromium exited during startup (code {:?}, signal {:?})", status.code(), status));
        }
        if let Ok(text) = std::fs::read_to_string(Path::new(&profile).join("DevToolsActivePort")) {
            if let Some(first) = text.lines().next() {
                if !first.trim().is_empty() {
                    port = first.trim().to_string();
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    if port.is_empty() {
        let _ = child.start_kill();
        return Err("chromium never published a debug port".into());
    }
    let http_base = format!("http://127.0.0.1:{port}");
    let ws_url = own_tab(&http_base, true).await.ok_or("no CDP page target")?;
    let mut session = connect(ws_url, http_base.clone(), Some(child), false).await?;
    // give the bridge a page its content script matches, so the worker wakes
    let _ = session.call("Page.navigate", json!({"url": wake_url()})).await;
    Ok(session)
}

async fn attach(base: &str) -> Result<Session, String> {
    let http_base = base.replace("ws://", "http://").replace("wss://", "https://");
    let http_base = http_base.trim_end_matches('/').to_string();
    let ws_url = match existing_page(&http_base).await {
        Some(u) => u,
        None => own_tab(&http_base, false).await.ok_or_else(|| format!("no CDP page target at {base}"))?,
    };
    connect(ws_url, http_base, None, true).await
}

async fn connect(ws_url: String, http_base: String, child: Option<tokio::process::Child>, attached: bool) -> Result<Session, String> {
    let (ws, _resp) = connect_async(&ws_url).await.map_err(|e| format!("cdp connect {ws_url}: {e}"))?;
    eprintln!("[browser] cdp session on {ws_url}");
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    let console: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>> = Arc::new(Mutex::new(HashMap::new()));
    tokio::spawn(pump(ws, rx, console.clone(), pending.clone(), frame_tx().clone()));
    let mut session = Session { tx, console, pending, http_base, child, attached };
    session.call("Runtime.enable", json!({})).await?;
    session.call("Page.enable", json!({})).await?;
    session.call("Log.enable", json!({})).await?;
    Ok(session)
}

async fn devtools_list(http_base: &str) -> Vec<Value> {
    let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(5)).build() else { return Vec::new() };
    let Ok(res) = client.get(format!("{http_base}/json/list")).send().await else { return Vec::new() };
    let Ok(v) = res.json::<Value>().await else { return Vec::new() };
    v.as_array().cloned().unwrap_or_default()
}

fn is_page(v: &Value) -> bool {
    v.get("type").and_then(Value::as_str) == Some("page")
}

fn page_ws(v: &Value) -> Option<String> {
    v.get("webSocketDebuggerUrl").and_then(Value::as_str).map(str::to_string)
}

fn t_url(v: &Value) -> &str {
    v.get("url").and_then(Value::as_str).unwrap_or("")
}

fn page_url(v: &Value) -> &str {
    v.get("url").and_then(Value::as_str).unwrap_or("")
}

/// Own a page target for the session. With `prune`, stray page targets
/// (extension tabs, oauth flows) are closed first — they otherwise hijack
/// target selection and screencast. Pure HTTP DevTools API; no websockets.
async fn own_tab(http_base: &str, prune: bool) -> Option<String> {
    let list = devtools_list(http_base).await;
    let mut ours = list.iter().find(|t| is_page(t) && page_url(t) == "about:blank").cloned();
    if ours.is_none() {
        let v = client_get_json(http_base, "/json/new?about:blank", true).await?;
        if page_ws(&v).is_some() {
            ours = Some(v);
        }
    }
    let ours = ours?;
    if prune {
        for t in &list {
            if is_page(t) && tid(t) != tid(&ours) {
                let _ = client_get_json(http_base, &format!("/json/close/{}", tid(t)), false).await;
            }
        }
    }
    page_ws(&ours)
}

fn tid(t: &Value) -> String {
    t.get("id").and_then(Value::as_str).unwrap_or("").to_string()
}

/// Pids of chromium processes bound to exactly this user-data-dir.
fn profile_holders(profile: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else { return out };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.parse::<u32>().ok() else { continue };
        let Ok(cmd) = std::fs::read_to_string(e.path().join("cmdline")) else { continue };
        let args: Vec<&str> = cmd.split('\0').filter(|s| !s.is_empty()).collect();
        let Some(prog) = args.first() else { continue };
        if !prog.contains("chrom") {
            continue;
        }
        let bound = args.iter().skip(1).any(|a| {
            *a == profile || a == &format!("--user-data-dir={profile}")
        });
        if bound {
            out.push(pid);
        }
    }
    out
}

async fn client_get_json(http_base: &str, path: &str, put: bool) -> Option<Value> {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build().ok()?;
    let res = if put {
        client.put(format!("{http_base}{path}")).send().await.ok()?
    } else {
        client.get(format!("{http_base}{path}")).send().await.ok()?
    };
    res.json::<Value>().await.ok()
}

/// First sane http(s) page of a foreign browser, if any.
async fn existing_page(http_base: &str) -> Option<String> {
    devtools_list(http_base).await.into_iter()
        .find(|t| {
            is_page(t) && (page_url(t).starts_with("http://") || page_url(t).starts_with("https://"))
                && !page_url(t).contains("chrome-extension://")
        })
        .and_then(|t| page_ws(&t))
}

/// Origin allowlist for attached (foreign) browsers; own headless is a sandbox.
fn origin_allowed(url: &str) -> Result<(), String> {
    let host = url.split("://").nth(1).and_then(|rest| rest.split(['/', '?', '#']).next())
        .and_then(|hp| hp.rsplit_once(':').map(|(h, _)| h.to_string()))
        .unwrap_or_default();
    let allow: Vec<String> = std::env::var("SOPHIA_BROWSER_ALLOW")
        .unwrap_or_else(|_| "127.0.0.1,localhost".into())
        .split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if allow.iter().any(|a| *a == host) {
        Ok(())
    } else {
        Err(format!("origin {host:?} not in SOPHIA_BROWSER_ALLOW ({})", allow.join(",")))
    }
}

fn decode_b64(input: &str) -> Vec<u8> {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut buf = 0u32;
    let mut bits = 0;
    for &c in input.as_bytes() {
        if c == b'=' {
            break;
        }
        let Some(idx) = T.iter().position(|&t| t == c) else { continue };
        buf = (buf << 6) | idx as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

fn js_str(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

fn v_val(v: &Value) -> String {
    v.get("value")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| v.to_string())
}

/// Execute one browser tool call; returns the text the agent sees.
pub async fn run(args: &Value) -> Result<String, String> {
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    if action == "close" {
        let mut guard = session_mutex().lock().await;
        if let Some(mut session) = guard.take() {
            if let Some(mut child) = session.child.take() {
                let _ = child.start_kill();
            }
            return Ok("browser closed".into());
        }
        return Ok("no browser running".into());
    }

    ensure().await?;
    if action == "agent" {
        // gate + call must run WITHOUT holding the session guard: the gate
        // may relaunch the browser, which needs the same mutex
        ensure_bridge_gated().await?;
        let base = session_base().await.ok_or("no browser session")?;
        let v = agent_call(&base, args).await?;
        return Ok(match v {
            Value::Object(_) | Value::Array(_) => serde_json::to_string(&v).unwrap_or_else(|_| v.to_string()),
            other => other.to_string(),
        });
    }
    let mut guard = session_mutex().lock().await;
    let session = guard.as_mut().ok_or("browser session vanished")?;

    match action {
        "open" => {
            let url = args.get("url").and_then(Value::as_str).ok_or("open needs `url`")?;
            if session.attached {
                origin_allowed(url)?;
            }
            session.call("Page.navigate", json!({"url": url})).await?;
            for _ in 0..100 {
                let ready = session.eval("document.readyState").await?;
                if ready.get("value").and_then(Value::as_str) == Some("complete") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            let title = session.eval("document.title").await?;
            Ok(format!("opened {} — title: {}", url, title.get("value").and_then(Value::as_str).unwrap_or("?")))
        }
        // A second surface in the SAME browser window: new tab, current tab
        // untouched. The owner watches one window; tools that need a sibling
        // page (a backend UI beside the app) use this instead of hijacking.
        "newtab" => {
            let url = args.get("url").and_then(Value::as_str).ok_or("newtab needs `url`")?;
            if session.attached {
                origin_allowed(url)?;
            }
            session.call("Target.createTarget", json!({"url": url, "background": false})).await?;
            Ok(format!("opened {} in a new tab", url))
        }
        "snapshot" => {
            let expr = r#"(() => {
                const flat = (s) => String(s || '').replace(/\s+/g, ' ').trim();
                const links = [...document.querySelectorAll('a[href]')].slice(0, 20)
                    .map((a) => ({ text: flat(a.textContent).slice(0, 80), href: a.href }));
                return JSON.stringify({
                    url: location.href, title: document.title, ready: document.readyState,
                    text: flat(document.body && document.body.innerText).slice(0, 4000), links,
                });
            })()"#;
            let v = session.eval(expr).await?;
            let mut out = v.get("value").and_then(Value::as_str).unwrap_or("{}").to_string();
            // Frame visibility: the read above is top-document-only. The
            // sophia-agent bridge registers every frame in the tab (cross-origin
            // included), so append each child frame's text — an iframe-blind
            // snapshot is how an agent concludes a control that is plainly on
            // screen does not exist. Best-effort: never fail the snapshot on it.
            {
                let base = session.http_base.clone();
                match agent_call(&base, &json!({"op": "frames"})).await {
                    Ok(fv) => {
                        let frames = fv_frames(&fv);
                        let top_url = serde_json::from_str::<Value>(&out).ok()
                            .and_then(|p| p.get("url").and_then(Value::as_str).map(str::to_string));
                        let mut added = 0;
                        for f in &frames {
                            if added >= 3 {
                                break;
                            }
                            let furl = f.get("url").and_then(Value::as_str).unwrap_or("");
                            if furl.is_empty() || top_url.as_deref() == Some(furl) {
                                continue;
                            }
                            added += 1;
                            out.push_str(&format!("\nframe: {furl}"));
                            match agent_call(&base, &json!({"op": "exec", "frame": furl})).await {
                                Ok(ev) => {
                                    let t = ev_value(&ev);
                                    out.push_str(&format!(" [{}]\n", t.chars().take(1200).collect::<String>()));
                                }
                                Err(e) => out.push_str(&format!(" [unreadable: {e}]")),
                            }
                        }
                        if added == 0 {
                            out.push_str("\nframes: (none beyond the top document)");
                        }
                    }
                    Err(e) => out.push_str(&format!(
                        "\nframes: (bridge unavailable: {e}) — top document only"
                    )),
                }
            }
            let cons: Vec<String> = {
                let buf = session.console.lock().await;
                buf.iter().rev().take(10).rev().cloned().collect()
            };
            if !cons.is_empty() {
                out.push_str("\nconsole:\n");
                for c in &cons {
                    out.push_str("- ");
                    out.push_str(c);
                    out.push('\n');
                }
            }
            Ok(out)
        }
        // Pixel strategy: CDP Input events are frame-agnostic — they reach
        // whatever is rendered at the given viewport coordinates, including
        // cross-origin iframes and shadow DOM that selectors/eval cannot
        // touch. Coordinates are CSS pixels; with dpr=1 they match the
        // screenshot 1:1, otherwise scale by innerWidth / pngWidth.
        "click_xy" => {
            let x = args.get("x").and_then(Value::as_f64).ok_or("click_xy needs `x`")?;
            let y = args.get("y").and_then(Value::as_f64).ok_or("click_xy needs `y`")?;
            for (ty, buttons) in [("mouseMoved", 0), ("mousePressed", 1), ("mouseReleased", 0)] {
                session.call("Input.dispatchMouseEvent", json!({
                    "type": ty, "x": x, "y": y, "button": "left",
                    "buttons": buttons, "clickCount": 1,
                })).await?;
            }
            Ok(format!("clicked viewport pixel ({x}, {y})"))
        }
        "insert_text" => {
            let t = args.get("text").and_then(Value::as_str).ok_or("insert_text needs `text`")?;
            session.call("Input.insertText", json!({"text": t})).await?;
            Ok(format!("inserted {} chars into the focused element", t.chars().count()))
        }
        "press_key" => {
            let key = args.get("key").and_then(Value::as_str).unwrap_or("Enter");
            let (code, vk, text): (&str, u32, &str) = match key {
                "Enter" => ("Enter", 13, "\r"),
                "Tab" => ("Tab", 9, "\t"),
                "Escape" => ("Escape", 27, ""),
                "Backspace" => ("Backspace", 8, ""),
                "ArrowDown" => ("ArrowDown", 40, ""),
                "ArrowUp" => ("ArrowUp", 38, ""),
                other => (other, 0, other),
            };
            for ty in ["keyDown", "keyUp"] {
                session.call("Input.dispatchKeyEvent", json!({
                    "type": ty, "key": key, "code": code,
                    "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk,
                    "text": if ty == "keyDown" { text } else { "" },
                })).await?;
            }
            Ok(format!("pressed {key}"))
        }
        "click" => {
            let sel = args.get("selector").and_then(Value::as_str).ok_or("click needs `selector`")?;
            let sel_js = js_str(sel);
            let expr = format!(r#"(() => {{
                const el = document.querySelector({sel_js});
                if (!el) return 'NO_MATCH';
                el.scrollIntoView({{block: 'center'}});
                el.click();
                const flat = (s) => String(s || '').replace(/\s+/g, ' ').trim();
                return 'clicked: ' + flat(el.innerText || el.value || el.tagName).slice(0, 120);
            }})()"#);
            let v = session.eval(&expr).await?;
            Ok(v_val(&v))
        }
        "type" => {
            let sel = args.get("selector").and_then(Value::as_str).ok_or("type needs `selector`")?;
            let text = args.get("text").and_then(Value::as_str).unwrap_or("");
            let sel_js = js_str(sel);
            let text_js = js_str(text);
            let expr = format!(r#"(() => {{
                const el = document.querySelector({sel_js});
                if (!el) return 'NO_MATCH';
                el.focus();
                if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {{
                    const proto = el.tagName === 'INPUT' ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype;
                    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, {text_js});
                }} else {{
                    document.execCommand('insertText', false, {text_js});
                }}
                el.dispatchEvent(new Event('input', {{bubbles: true}}));
                el.dispatchEvent(new Event('change', {{bubbles: true}}));
                return 'typed into ' + (el.tagName || 'contenteditable');
            }})()"#);
            let v = session.eval(&expr).await?;
            Ok(v_val(&v))
        }
        "eval" => {
            let expr = args.get("expression").and_then(Value::as_str).ok_or("eval needs `expression`")?;
            let v = session.eval(expr).await?;
            let text = if v.get("value").is_some() { v["value"].to_string() } else { v.to_string() };
            Ok(text.chars().take(2000).collect())
        }
        "screenshot" => {
            let res = session.call("Page.captureScreenshot", json!({"format": "png"})).await?;
            let b64 = res.get("data").and_then(Value::as_str).ok_or("no screenshot data")?;
            let dir = std::env::var("SOPHIA_BROWSER_SHOTS").unwrap_or_else(|_| "/tmp/sophia-browser-shots".into());
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let name = format!("shot-{}.png", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
            let path = Path::new(&dir).join(name);
            std::fs::write(&path, decode_b64(b64)).map_err(|e| e.to_string())?;
            Ok(format!("saved {}", path.display()))
        }
        "tabs" => {
            let res = reqwest::Client::builder().timeout(Duration::from_secs(5)).build().map_err(|e| e.to_string())?
                .get(format!("{}/json/list", session.http_base)).send().await.map_err(|e| e.to_string())?;
            let list: Value = res.json().await.map_err(|e| e.to_string())?;
            let lines: Vec<String> = list.as_array().map(|arr| arr.iter().map(|t| {
                format!("- [{}] {} — {}", t.get("type").and_then(Value::as_str).unwrap_or("?"),
                        t.get("title").and_then(Value::as_str).unwrap_or(""),
                        t.get("url").and_then(Value::as_str).unwrap_or(""))
            }).collect()).unwrap_or_default();
            Ok(lines.join("\n"))
        }
        other => Err(format!("unknown browser action {other:?} (open|snapshot|click|type|eval|screenshot|tabs|agent|close)")),
    }
}

/// Bring up (or reuse) the browser session: attach when SOPHIA_BROWSER_CDP_URL
/// points at a live browser, otherwise own a headless chromium.
pub async fn ensure() -> Result<(), String> {
    let mut guard = session_mutex().lock().await;
    // Dead-session recovery: if the browser child exited (crash, owner closed
    // the window, OOM), the stale session would answer every later call with
    // "cdp connection closed" forever. Drop it and relaunch on next use.
    let dead = guard.as_mut().map(|s| match s.child.as_mut() {
        Some(c) => c.try_wait().ok().flatten().is_some(),
        None => false, // attached session: no child to poll
    }).unwrap_or(false);
    if dead {
        *guard = None;
    }
    if guard.is_none() {
        let session = match std::env::var("SOPHIA_BROWSER_CDP_URL").ok().filter(|u| !u.is_empty()) {
            Some(url) => attach(&url).await?,
            None => launch().await?,
        };
        *guard = Some(session);
    }
    Ok(())
}

/// Turn on CDP screencast so /v1/browser/stream has frames to push.
pub async fn start_screencast() -> Result<(), String> {
    let mut guard = session_mutex().lock().await;
    let session = guard.as_mut().ok_or("no browser session")?;
    session.call("Page.startScreencast", json!({"format": "jpeg", "quality": 60, "maxWidth": 1280, "maxHeight": 800})).await?;
    eprintln!("[browser] startScreencast acked");
    Ok(())
}

/// One-shot JPEG of the current page (pane refresh on open / after tool results).
pub async fn shot() -> hyper::Response<crate::body::Chan> {
    if let Err(e) = ensure().await {
        return crate::state::with_status(json!({"error": e}), 500);
    }
    let res = {
        let mut guard = session_mutex().lock().await;
        match guard.as_mut() {
            Some(session) => session.call("Page.captureScreenshot", json!({"format": "jpeg", "quality": 60})).await,
            None => Err("no browser session".into()),
        }
    };
    let b64 = match res.ok().and_then(|v| v.get("data").and_then(Value::as_str).map(str::to_string)) {
        Some(b) => b,
        None => return crate::state::with_status(json!({"error": "capture failed"}), 500),
    };
    hyper::Response::builder()
        .header("cache-control", "no-store")
        .header("content-type", "image/jpeg")
        .body(crate::body::from_bytes(bytes::Bytes::from(decode_b64(&b64))))
        .expect("static response")
}

/// SSE stream of screencast frames for the web UI's split pane.
pub async fn stream_response() -> hyper::Response<crate::body::Chan> {
    if let Err(e) = ensure().await {
        return crate::state::with_status(json!({"error": e}), 500);
    }
    if let Err(e) = start_screencast().await {
        return crate::state::with_status(json!({"error": e}), 500);
    }
    let (tx, rx) = mpsc::channel::<bytes::Bytes>(64);
    let mut frames = subscribe_frames();
    // hand the new subscriber the current page immediately
    {
        let shot_val = {
            let mut guard = session_mutex().lock().await;
            match guard.as_mut() {
                Some(session) => session.call("Page.captureScreenshot", json!({"format": "jpeg", "quality": 60})).await.ok(),
                None => None,
            }
        };
        if let Some(b64) = shot_val.and_then(|v| v.get("data").and_then(Value::as_str).map(str::to_string)) {
            let _ = frame_tx().send(json!({"frame": b64}).to_string());
        }
    }
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(15));
        loop {
            tokio::select! {
                frame = frames.recv() => {
                    match frame {
                        Ok(payload) => {
                            if tx.send(bytes::Bytes::from(format!("data: {payload}\n\n"))).await.is_err() {
                                eprintln!("[dbg] relay tx send failed (body gone)");
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(e) => { eprintln!("[dbg] relay broadcast err {e:?}"); break },
                    }
                }
                _ = tick.tick() => {
                    // end the stream once the browser is gone so the pane can
                    // show a closed state instead of a dead feed
                    let alive = session_mutex().try_lock().map(|g| g.is_some()).unwrap_or(true);
                    if !alive {
                        let _ = tx.send(bytes::Bytes::from("event: closed\ndata: {}\n\n")).await;
                        break;
                    }
                    if tx.send(bytes::Bytes::from(": ping\n\n")).await.is_err() {
                        eprintln!("[dbg] relay ping failed (body gone)");
                        break;
                    }
                }
            }
        }
    });
    crate::state::sse_res(rx)
}
