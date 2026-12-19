//! Port-80 listener: HTTP -> HTTPS 308 redirects, with two local exemptions:
//! - `/__proxy/*` — local endpoints (metrics), never redirected
//! - `/.well-known/acme-challenge/*` — never redirected (HTTP-01 fallback
//!   space; TLS-ALPN-01 is the primary issuance path)

use std::net::SocketAddr;
use std::sync::Arc;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tracing::{debug, warn};

use crate::intelligence::ProxyStats;

/// Metrics path prefix served locally on the HTTP port.
pub const PROXY_METRICS_PATH: &str = "/__proxy/metrics";
/// ACME challenge prefix: exempt from redirect.
pub const ACME_CHALLENGE_PREFIX: &str = "/.well-known/acme-challenge/";

/// Run the redirect server until the socket errors or the task is cancelled.
pub async fn serve(listener: TcpListener, stats: Arc<ProxyStats>) {
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(pair) => stream_and_peer(pair),
            Err(e) => {
                warn!(%e, "redirect accept failed");
                return;
            }
        };
        let stats = stats.clone();
        tokio::spawn(async move {
            if let Err(e) = handle(stream, peer, stats).await {
                debug!(%e, %peer, "redirect connection error");
            }
        });
    }
}

fn stream_and_peer((stream, peer): (TcpStream, SocketAddr)) -> (TcpStream, SocketAddr) {
    (stream, peer)
}

async fn handle(
    mut stream: TcpStream,
    peer: SocketAddr,
    stats: Arc<ProxyStats>,
) -> std::io::Result<()> {
    let mut buf = vec![0u8; 8192];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let Some((path, host)) = parse_request_line_and_host(&req) else {
        return respond(&mut stream, "400 Bad Request", &b"bad request"[..]).await;
    };

    if path.starts_with(PROXY_METRICS_PATH) {
        let body = stats.metrics_json().into_bytes();
        return respond_json(&mut stream, &body).await;
    }
    if path.starts_with(ACME_CHALLENGE_PREFIX) {
        // No HTTP-01 responder here; do not redirect (avoids challenge loops).
        return respond(&mut stream, "404 Not Found", &b"not found"[..]).await;
    }

    let host_only = host.split(':').next().unwrap_or(&host);
    let location = format!("https://{host_only}{path}");
    let mut resp = String::new();
    resp.push_str("HTTP/1.1 308 Permanent Redirect\r\n");
    resp.push_str(&format!("Location: {location}\r\n"));
    resp.push_str("Content-Length: 0\r\n");
    resp.push_str("Connection: close\r\n\r\n");
    stream.write_all(resp.as_bytes()).await?;
    stream.flush().await?;
    debug!(%peer, %location, "redirected");
    Ok(())
}

/// Extract `(path, host)` from a request's first line + Host header.
fn parse_request_line_and_host(req: &str) -> Option<(String, String)> {
    let mut lines = req.lines();
    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let _method = parts.next()?;
    let path = parts.next()?.to_string();
    let host = lines.find_map(|l| {
        let (name, value) = l.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("host") {
            Some(value.trim().to_string())
        } else {
            None
        }
    })?;
    Some((path, host))
}

async fn respond(stream: &mut TcpStream, status: &str, body: &[u8]) -> std::io::Result<()> {
    let mut resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    resp.extend_from_slice(body);
    stream.write_all(&resp).await?;
    stream.flush().await
}

async fn respond_json(stream: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await
}

/// Unit-testable piece: redirect target construction.
pub fn redirect_target(host: &str, path_and_query: &str) -> String {
    let host_only = host.split(':').next().unwrap_or(host);
    format!("https://{host_only}{path_and_query}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_path_and_host() {
        let req = "GET /a/b?x=1 HTTP/1.1\r\nHost: Example.com:8080\r\n\r\n";
        let (path, host) = parse_request_line_and_host(req).unwrap();
        assert_eq!(path, "/a/b?x=1");
        assert_eq!(host, "Example.com:8080");
    }

    #[test]
    fn redirect_strips_port_and_keeps_query() {
        assert_eq!(
            redirect_target("Example.com:80", "/a?b=1"),
            "https://Example.com/a?b=1"
        );
    }
}