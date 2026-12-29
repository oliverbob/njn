//! Integration tests: the redirector and the proxy exercised over real
//! sockets against a hand-rolled mock upstream.

use std::sync::Arc;
use std::time::Duration;

use auto_https_proxy::config::{AcmeSection, CompressionSection, Config, Route, ServerSection};
use auto_https_proxy::intelligence::ProxyStats;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const DOMAIN: &str = "app.example.com";

/// One parsed HTTP response.
struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Minimal HTTP/1.1 client: one request, read to EOF, de-chunk if needed.
async fn get(port: u16, host: &str, path: &str, extra: &[(&str, &str)]) -> Resp {
    let mut sock = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    for (k, v) in extra {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    sock.read_to_end(&mut buf).await.unwrap();

    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("no header/body separator");
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let body = buf[split + 4..].to_vec();

    let mut lines = head.lines();
    let status: u16 = lines
        .next()
        .expect("no status line")
        .split(' ')
        .nth(1)
        .expect("no status code")
        .parse()
        .expect("status not a number");
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            Some((k.trim().to_lowercase(), v.trim().to_string()))
        })
        .collect();

    let body = if headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.contains("chunked"))
    {
        dechunk(body)
    } else {
        body
    };
    Resp {
        status,
        headers,
        body,
    }
}

fn dechunk(mut data: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = data.windows(2).position(|w| w == b"\r\n") {
        let size_line = String::from_utf8_lossy(&data[..pos]).trim().to_string();
        // Chunk extensions (after ';') are ignored.
        let size = usize::from_str_radix(size_line.split(';').next().unwrap_or(""), 16)
            .unwrap_or(0);
        data = data[pos + 2..].to_vec();
        if size == 0 {
            break;
        }
        let take = size.min(data.len());
        out.extend_from_slice(&data[..take]);
        data = data[take..].to_vec();
    }
    out
}

fn test_config(upstream: &str) -> Config {
    Config {
        acme: AcmeSection {
            email: "test@example.com".into(),
            cache_dir: "./acme_cache_test".into(),
            production: false,
        },
        server: ServerSection {
            http_port: 0,
            https_port: 0,
        },
        compression: CompressionSection::default(),
        tunnel: Default::default(),
        routes: vec![Route {
            domain: DOMAIN.into(),
            upstream: upstream.into(),
        }],
    }
}

/// Mock upstream: serves fixed responses keyed by path.
async fn spawn_mock_upstream() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(serve_upstream(listener));
    port
}

async fn serve_upstream(listener: TcpListener) {
    let body_big: Vec<u8> = (0..2000).map(|i| (b'a' + (i % 26) as u8) % 26 + b'a').collect();
    loop {
        let Ok((mut sock, _)) = listener.accept().await else {
            return;
        };
        let body_big = body_big.clone();
        tokio::spawn(async move {
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| req_split_path(l))
                .unwrap_or("/")
                .to_string();
            let header_val = |name: &str| -> String {
                req.lines()
                    .skip(1)
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case(name) {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default()
            };

            let (status, ctype, extra, body): (&str, &str, &str, Vec<u8>) = match path.as_str() {
                "/json" => ("200 OK", "application/json", "", body_big.clone()),
                "/gz" => (
                    "200 OK",
                    "application/json",
                    "Content-Encoding: gzip\r\n",
                    b"pretend-gzip-bytes".to_vec(),
                ),
                "/png" => (
                    "200 OK",
                    "image/png",
                    "",
                    vec![0x89, b'P', 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A],
                ),
                "/small" => ("200 OK", "application/json", "", b"{\"ok\":1}".to_vec()),
                "/echo-headers" => (
                    "200 OK",
                    "text/plain",
                    "",
                    format!(
                        "xff={};proto={};host={}",
                        header_val("x-forwarded-for"),
                        header_val("x-forwarded-proto"),
                        header_val("x-forwarded-host"),
                    )
                    .into_bytes(),
                ),
                "/ws" => (
                    "101 Switching Protocols",
                    "",
                    "Connection: upgrade\r\nUpgrade: websocket\r\n",
                    vec![],
                ),
                _ => ("404 Not Found", "text/plain", "", b"nf".to_vec()),
            };

            let mut resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            resp.extend_from_slice(&body);
            let _ = sock.write_all(&resp).await;
            let _ = sock.flush().await;
        });
    }
}

fn req_split_path(line: &str) -> Option<&str> {
    line.split(' ').nth(1)
}

async fn spawn_proxy(upstream: &str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = auto_https_proxy::proxy::build_state(test_config(upstream));
    tokio::spawn(auto_https_proxy::proxy::serve_plain(listener, state));
    port
}

async fn spawn_redirector() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let stats = Arc::new(ProxyStats::new());
    tokio::spawn(auto_https_proxy::redirect::serve(listener, stats));
    port
}

async fn timeout<T>(fut: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), fut)
        .await
        .expect("test timed out")
}

#[tokio::test]
async fn redirect_308_with_location() {
    let port = spawn_redirector().await;
    let r = timeout(get(port, DOMAIN, "/test?a=1", &[])).await;
    assert_eq!(r.status, 308);
    assert_eq!(
        r.header("location"),
        Some(&format!("https://{DOMAIN}/test?a=1")[..])
    );
}

#[tokio::test]
async fn metrics_endpoint_not_redirected() {
    let port = spawn_redirector().await;
    let r = timeout(get(port, DOMAIN, "/__proxy/metrics", &[])).await;
    assert_eq!(r.status, 200);
    assert!(String::from_utf8_lossy(&r.body).contains("total_requests"));
}

#[tokio::test]
async fn brotli_compression_end_to_end() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(
        proxy_port,
        DOMAIN,
        "/json",
        &[("Accept-Encoding", "br, gzip")],
    ))
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-encoding"), Some("br"));
    assert!(r
        .header("vary")
        .map(|v| v.to_ascii_lowercase().contains("accept-encoding"))
        .unwrap_or(false));

    // The body must brotli-decode back to the original 2000 bytes.
    use std::io::Read;
    let mut decoder = brotli::Decompressor::new(std::io::Cursor::new(&r.body), 4096);
    let mut decoded = Vec::new();
    decoder.read_to_end(&mut decoded).unwrap();
    assert_eq!(decoded.len(), 2000);
}

#[tokio::test]
async fn preencoded_gzip_passes_through() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(
        proxy_port,
        DOMAIN,
        "/gz",
        &[("Accept-Encoding", "br, gzip")],
    ))
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-encoding"), Some("gzip"));
    assert_eq!(&r.body, b"pretend-gzip-bytes");
}

#[tokio::test]
async fn png_not_compressed() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(proxy_port, DOMAIN, "/png", &[("Accept-Encoding", "br")])).await;
    assert_eq!(r.header("content-encoding"), None);
    assert_eq!(r.body.len(), 8);
}

#[tokio::test]
async fn small_body_not_compressed() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(proxy_port, DOMAIN, "/small", &[("Accept-Encoding", "br")])).await;
    assert_eq!(r.header("content-encoding"), None);
}

#[tokio::test]
async fn forwarded_headers_reach_upstream() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(proxy_port, DOMAIN, "/echo-headers", &[])).await;
    let body = String::from_utf8_lossy(&r.body);
    assert!(body.contains("xff=127.0.0.1"), "got: {body}");
    assert!(body.contains("proto=http"), "got: {body}");
    assert!(body.contains(&format!("host={DOMAIN}")), "got: {body}");
}

#[tokio::test]
async fn websocket_upgrade_not_compressed() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(
        proxy_port,
        DOMAIN,
        "/ws",
        &[("Connection", "Upgrade"), ("Upgrade", "websocket")],
    ))
    .await;
    assert_eq!(r.status, 101);
    assert_eq!(r.header("content-encoding"), None);
}

#[tokio::test]
async fn tunnel_end_to_end() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_test_writer()
        .try_init();
    // Proxy with a tunnel token configured.
    let mut cfg = test_config("http://127.0.0.1:1");
    cfg.tunnel = auto_https_proxy::config::TunnelSection {
        token: "secret".into(),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = listener.local_addr().unwrap().port();
    let state = auto_https_proxy::proxy::build_state(cfg);
    tokio::spawn(auto_https_proxy::proxy::serve_plain(listener, state));

    // Simulated agent: connect, register, answer one request.
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();
    let mut ready_tx = Some(ready_tx);
    let agent = tokio::spawn(async move {
        use futures::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::Message;
        let (mut ws, _) = tokio_tungstenite::connect_async(format!(
            "ws://127.0.0.1:{proxy_port}/_tunnel/agent"
        ))
        .await
        .unwrap();
        ws.send(Message::Text(
            serde_json::json!({"type": "register", "name": "testapp", "token": "secret"})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

        let mut channel = None;
        let mut request = Vec::new();
        let mut ready = false;
        while let Some(Ok(msg)) = ws.next().await {
            match msg {
                Message::Text(t) => {
                    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
                    if v["type"] == "registered" && !ready {
                        ready = true;
                        if let Some(tx) = ready_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                    if v["type"] == "open" {
                        channel = v["channel"].as_u64();
                    }
                }
                Message::Binary(b) => {
                    request.extend_from_slice(&b[8..]);
                    break;
                }
                _ => {}
            }
        }
        assert!(ready, "agent never got registered");
        assert!(request.starts_with(b"GET /hello "), "got: {:?}", request);
        assert!(channel.is_some());
        let ch = channel.unwrap().to_be_bytes().to_vec();
        let mut frame = ch.clone();
        frame.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 12\r\n\r\nhello tunnel");
        ws.send(Message::Binary(frame.into())).await.unwrap();
        ws.send(Message::Text(
            serde_json::json!({"type": "eof", "channel": channel.unwrap()})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        // Hold the connection open until the test finishes.
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });

    // Wait until the agent is registered before firing the request.
    ready_rx.await.unwrap();

    let r = timeout(get(proxy_port, "anything.example", "/t/testapp/hello", &[])).await;
    assert_eq!(r.status, 200);
    assert_eq!(&r.body, b"hello tunnel");
    agent.abort();
}

#[tokio::test]
async fn unknown_host_404() {
    let upstream_port = spawn_mock_upstream().await;
    let proxy_port = spawn_proxy(&format!("http://127.0.0.1:{upstream_port}")).await;
    let r = timeout(get(proxy_port, "nope.example.com", "/", &[])).await;
    assert_eq!(r.status, 404);
}