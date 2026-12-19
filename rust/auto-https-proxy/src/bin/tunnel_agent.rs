//! frp-style tunnel agent: dials an auto-https-proxy instance, registers
//! named tunnels, and bridges them to local TCP services.
//!
//! Usage:
//!   tunnel-agent --server ws://host:port/_tunnel/agent --token SECRET \
//!     --tunnel myapp=127.0.0.1:3000 [--tunnel other=127.0.0.1:4000]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::{SinkExt, StreamExt};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;

type ChanMap = Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<Vec<u8>>>>>;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut server: Option<String> = None;
    let mut token = String::new();
    let mut tunnels: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--server" if i + 1 < args.len() => {
                server = Some(args[i + 1].clone());
                i += 1;
            }
            "--token" if i + 1 < args.len() => {
                token = args[i + 1].clone();
                i += 1;
            }
            "--tunnel" if i + 1 < args.len() => {
                let spec = args[i + 1].clone();
                let Some((name, addr)) = spec.split_once('=') else {
                    eprintln!("bad --tunnel spec (want name=addr): {spec}");
                    std::process::exit(2);
                };
                tunnels.push((name.to_string(), addr.to_string()));
                i += 1;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let Some(server) = server else {
        eprintln!("--server is required");
        std::process::exit(2);
    };
    if tunnels.is_empty() {
        eprintln!("at least one --tunnel name=addr is required");
        std::process::exit(2);
    }

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let mut handles = Vec::new();
        for (name, addr) in tunnels {
            handles.push(tokio::spawn(run_tunnel(
                server.clone(),
                token.clone(),
                name,
                addr,
            )));
        }
        let mut failures = 0;
        for h in handles {
            match h.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    eprintln!("tunnel error: {e}");
                    failures += 1;
                }
                Err(e) => {
                    eprintln!("tunnel task panicked: {e}");
                    failures += 1;
                }
            }
        }
        if failures > 0 {
            std::process::exit(1);
        }
        Ok(())
    })
}

async fn run_tunnel(server: String, token: String, name: String, addr: String) -> anyhow::Result<()> {
    let (ws, _response) = tokio_tungstenite::connect_async(server).await?;
    let (mut sink, mut stream) = ws.split();

    // Dedicated writer task: all frame emission goes through this channel.
    let (writer_tx, mut writer_rx) = mpsc::unbounded_channel::<Message>();
    let writer = tokio::spawn(async move {
        while let Some(msg) = writer_rx.recv().await {
            if sink.send(msg).await.is_err() {
                break;
            }
        }
    });

    let register = serde_json::json!({"type": "register", "name": name, "token": token});
    writer_tx.send(Message::Text(register.to_string().into()))?;

    let channels: ChanMap = Arc::new(Mutex::new(HashMap::new()));

    while let Some(msg) = stream.next().await {
        let msg = msg?;
        match msg {
            Message::Text(text) => {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                if v.get("type").and_then(|t| t.as_str()) != Some("open") {
                    continue;
                }
                let Some(channel) = v.get("channel").and_then(|c| c.as_u64()) else {
                    continue;
                };
                let (tx, rx) = mpsc::unbounded_channel();
                channels.lock().unwrap().insert(channel, tx);
                let addr = addr.clone();
                let channels = channels.clone();
                let writer_tx = writer_tx.clone();
                tokio::spawn(async move {
                    bridge_channel(channel, addr, rx, writer_tx, channels).await;
                });
            }
            Message::Binary(bytes) => {
                if bytes.len() < 8 {
                    continue;
                }
                let (head, payload) = bytes.split_at(8);
                let Ok(channel_bytes) = <[u8; 8]>::try_from(head) else {
                    continue;
                };
                let channel = u64::from_be_bytes(channel_bytes);
                let tx = channels.lock().unwrap().get(&channel).cloned();
                if let Some(tx) = tx {
                    let _ = tx.send(payload.to_vec());
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    writer_tx.send(Message::Close(None)).ok();
    writer.abort();
    Ok(())
}

/// Bridge one tunneled stream: first payload is the full HTTP request;
/// everything after is piped from the local service back to the proxy.
async fn bridge_channel(
    channel: u64,
    addr: String,
    mut rx: mpsc::UnboundedReceiver<Vec<u8>>,
    writer_tx: mpsc::UnboundedSender<Message>,
    channels: ChanMap,
) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let finish = |writer_tx: &mpsc::UnboundedSender<Message>, channels: &ChanMap| {
        writer_tx
            .send(Message::Text(
                serde_json::json!({"type": "eof", "channel": channel}).to_string().into(),
            ))
            .ok();
        channels.lock().unwrap().remove(&channel);
    };

    let Ok(mut tcp) = tokio::net::TcpStream::connect(&addr).await else {
        finish(&writer_tx, &channels);
        return;
    };
    let Some(first) = rx.recv().await else {
        finish(&writer_tx, &channels);
        return;
    };
    if tcp.write_all(&first).await.is_err() {
        finish(&writer_tx, &channels);
        return;
    }

    let mut buf = [0u8; 8192];
    loop {
        match tcp.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let mut frame = Vec::with_capacity(buf.len() + 8);
                frame.extend_from_slice(&channel.to_be_bytes());
                frame.extend_from_slice(&buf[..n]);
                if writer_tx.send(Message::Binary(frame.into())).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    finish(&writer_tx, &channels);
}