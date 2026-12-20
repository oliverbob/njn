//! Live terminal: WebSocket <-> PTY sessions bound to the current workspace.
//!
//! One WS server on its own port (SOPHIA_WS_PORT or HTTP port + 1). Each
//! connection gets a PTY whose cwd is the agent workspace at connect time;
//! clients can respawn the session as `ssh <target>` mid-flight.
//!
//! Wire protocol (JSON text frames):
//!   in:  {"type":"in","data":...} | {"type":"resize","cols":c,"rows":r}
//!        | {"type":"ssh","target":...}
//!   out: {"type":"out","data":...} | {"type":"cwd","path":...}
//!        | {"type":"exit"}

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use futures_util::{SinkExt, StreamExt};
use portable_pty::{native_pty_system, CommandBuilder, MasterPty, PtySize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::WebSocketStream;

pub fn ws_port(main_port: u16) -> u16 {
    std::env::var("SOPHIA_WS_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(main_port + 1)
}

pub async fn serve(st: crate::state::Shared, port: u16) {
    // Loopback only: the terminal is a shell on the hosting machine; nothing
    // off-box should ever reach it (the tunnel carries HTTP on :2020 alone).
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[term] bind {port}: {e}");
            return;
        }
    };
    eprintln!("[term] websocket terminal listening on {port}");
    loop {
        let Ok((stream, _peer)) = listener.accept().await else { continue };
        let st2 = st.clone();
        tokio::spawn(async move {
            // LIVE mode: the terminal is a shell — require a valid session
            // token (?token=…) before the websocket handshake completes.
            let ws = if crate::auth::current_env().live {
                let sth = st2.clone();
                use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
                match tokio_tungstenite::accept_hdr_async(stream, move |req: &Request, resp: Response| {
                    let tok = req
                        .uri()
                        .query()
                        .and_then(|q| q.split('&').find_map(|p| p.strip_prefix("token=")))
                        .unwrap_or("");
                    if crate::auth::current_env().live {
                        // The terminal is a shell on the hosting machine: in
                        // LIVE mode only admin sessions may open one.
                        let ok = sth
                            .auth
                            .verify(tok)
                            .map(|s| s.admin)
                            .unwrap_or(false);
                        if !ok {
                            return Err(tokio_tungstenite::tungstenite::http::Response::builder()
                                .status(401)
                                .body(None)
                                .expect("static 401"));
                        }
                    }
                    Ok(resp)
                })
                .await
                {
                    Ok(ws) => ws,
                    Err(e) => {
                        eprintln!("[term] handshake rejected: {e}");
                        return;
                    }
                }
            } else {
                match tokio_tungstenite::accept_async(stream).await {
                    Ok(ws) => ws,
                    Err(e) => {
                        eprintln!("[term] handshake: {e}");
                        return;
                    }
                }
            };
            session(st2, ws).await;
        });
    }
}

/// Handles into one PTY session; swapped wholesale when respawning (ssh).
struct PtyHandles {
    writer: Arc<Mutex<Option<Box<dyn Write + Send>>>>,
    killer: Arc<Mutex<Option<Box<dyn portable_pty::ChildKiller + Send>>>>,
    master: Arc<Mutex<Option<Box<dyn MasterPty + Send>>>>,
}

fn shell() -> String {
    std::env::var("SHELL").unwrap_or_else(|_| "/bin/bash".into())
}

fn spawn_session(cwd: &std::path::Path, cmd: Option<&[String]>, out: mpsc::UnboundedSender<String>) -> Result<PtyHandles, String> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize { rows: 30, cols: 120, pixel_width: 0, pixel_height: 0 })
        .map_err(|e| format!("openpty: {e}"))?;
    let mut builder = match cmd {
        Some(parts) => {
            let mut b = CommandBuilder::new(parts[0].as_str());
            for a in parts.iter().skip(1) {
                b.arg(a.as_str());
            }
            b
        }
        None => {
            let mut b = CommandBuilder::new(shell().as_str());
            b.arg("-i");
            b
        }
    };
    builder.cwd(cwd.to_path_buf());
    let child = pair.slave.spawn_command(builder).map_err(|e| format!("spawn: {e}"))?;
    let killer = child.clone_killer();
    let reader = pair.master.try_clone_reader().map_err(|e| format!("reader: {e}"))?;
    let writer = pair.master.take_writer().map_err(|e| format!("writer: {e}"))?;
    drop(pair.slave);

    // PTY reads block; keep them on a real thread, folding split UTF-8 back
    // together before handing decoded chunks to the socket writer.
    let out1 = out.clone();
    std::thread::spawn(move || {
        let mut reader = reader;
        let mut buf = [0u8; 8192];
        let mut pending: Vec<u8> = Vec::new();
        loop {
            match reader.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    pending.extend_from_slice(&buf[..n]);
                    match std::str::from_utf8(&pending) {
                        Ok(s) => {
                            let _ = out1.send(json!({"type": "out", "data": s}).to_string());
                            pending.clear();
                        }
                        Err(e) if e.valid_up_to() > 0 => {
                            let cut = e.valid_up_to();
                            let s = String::from_utf8_lossy(&pending[..cut]).into_owned();
                            let _ = out1.send(json!({"type": "out", "data": s}).to_string());
                            pending.drain(..cut);
                        }
                        Err(_) => {
                            let s = String::from_utf8_lossy(&pending).into_owned();
                            pending.clear();
                            let _ = out1.send(json!({"type": "out", "data": s}).to_string());
                        }
                    }
                }
            }
        }
        let _ = out1.send(json!({"type": "exit"}).to_string());
    });

    let out2 = out.clone();
    std::thread::spawn(move || {
        let mut child = child;
        let _ = child.wait();
        let _ = out2.send(json!({"type": "exit"}).to_string());
    });

    Ok(PtyHandles {
        writer: Arc::new(Mutex::new(Some(writer))),
        killer: Arc::new(Mutex::new(Some(killer))),
        master: Arc::new(Mutex::new(Some(pair.master))),
    })
}



async fn session(
    st: crate::state::Shared,
    mut ws: WebSocketStream<tokio::net::TcpStream>,
) {
    let cwd = st
        .workspace
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/")));
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let mut handles = match spawn_session(&cwd, None, out_tx.clone()) {
        Ok(h) => h,
        Err(e) => {
            let _ = ws.send(WsMessage::Text(json!({"type": "out", "data": format!("pty: {e}\r\n")}).to_string().into())).await;
            return;
        }
    };
    let _ = ws.send(WsMessage::Text(json!({"type": "cwd", "path": cwd.display().to_string()}).to_string().into())).await;

    loop {
        tokio::select! {
            incoming = ws.next() => {
                match incoming {
                    None => break,
                    Some(Err(_)) => break,
                    Some(Ok(WsMessage::Text(text))) => {
                        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
                        match v.get("type").and_then(Value::as_str) {
                            Some("in") => {
                                if let Some(data) = v.get("data").and_then(Value::as_str) {
                                    let mut guard = handles.writer.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(w) = guard.as_mut() {
                                        let _ = w.write_all(data.as_bytes());
                                        let _ = w.flush();
                                    }
                                }
                            }
                            Some("resize") => {
                                let cols = v.get("cols").and_then(Value::as_u64).unwrap_or(120).clamp(20, 400) as u16;
                                let rows = v.get("rows").and_then(Value::as_u64).unwrap_or(30).clamp(5, 200) as u16;
                                let mut guard = handles.master.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(m) = guard.as_mut() {
                                    let _ = m.resize(PtySize { rows, cols, pixel_width: 0, pixel_height: 0 });
                                }
                            }
                            Some("ssh") => {
                                let Some(target) = v.get("target").and_then(Value::as_str).filter(|t| !t.is_empty() && !t.contains('\n')) else { continue };
                                if let Some(k) = handles.killer.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                                    let _ = k.kill();
                                }
                                match spawn_session(&cwd, Some(&["ssh".to_string(), "-t".to_string(), target.to_string()]), out_tx.clone()) {
                                    Ok(fresh) => {
                                        handles = fresh;
                                        let _ = ws.send(WsMessage::Text(json!({"type": "out", "data": format!("\r\n\x1b[33m[ssh {target}]\r\n")}).to_string().into())).await;
                                    }
                                    Err(e) => {
                                        let _ = ws.send(WsMessage::Text(json!({"type": "out", "data": format!("ssh: {e}\r\n")}).to_string().into())).await;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Some(Ok(_)) => {}
                }
            }
            out = out_rx.recv() => {
                match out {
                    None => break,
                    Some(s) => {
                        if ws.send(WsMessage::Text(s.into())).await.is_err() { break }
                    }
                }
            }
        }
    }
    {
        let mut guard = handles.killer.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = guard.as_mut() {
            let _ = k.kill();
        }
    }
}
