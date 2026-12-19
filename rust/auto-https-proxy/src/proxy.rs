//! Reverse proxy: TLS/plain accept loops, Host routing, WebSocket tunnels,
//! header rewriting, upstream pooling, and streaming response compression.

use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::{Buf, Bytes, BytesMut};
use http::header::{ACCEPT_ENCODING, CONNECTION, HOST, UPGRADE};
use http::{HeaderMap, HeaderValue, Request, Response, StatusCode};
use http_body::{Body as _, Frame};
use hyper::body::Incoming;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWriteExt, ReadBuf, copy_bidirectional};
use tokio::net::{TcpListener, TcpStream};
use tracing::{debug, warn};

use crate::compression::{self, CompressedBody};
use crate::config::{Config, CompressionSection};
use crate::intelligence::ProxyStats;

/// Boxed error for forwarding failures.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Hop-by-hop headers that must not be forwarded (RFC 9110 §7.6.1).
const HOP_BY_HOP: [&str; 11] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authenticate",
    "proxy-authenticate",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

/// Shared per-process state for all handlers.
pub struct ProxyState {
    pub cfg: Arc<Config>,
    pub client: hyper_util::client::legacy::Client<HttpConnector, Incoming>,
    pub stats: Arc<ProxyStats>,
    pub tunnels: Arc<crate::tunnel::TunnelRegistry>,
}

pub fn build_state(cfg: Config) -> Arc<ProxyState> {
    let client = hyper_util::client::legacy::Client::builder(
        hyper_util::rt::TokioExecutor::new(),
    )
    .build(HttpConnector::new());
    Arc::new(ProxyState {
        cfg: Arc::new(cfg),
        client,
        stats: Arc::new(ProxyStats::new()),
        tunnels: Arc::new(crate::tunnel::TunnelRegistry::new()),
    })
}
/// Serve plain HTTP (integration tests, local dev without certs).
pub async fn serve_plain(listener: TcpListener, state: Arc<ProxyState>) {
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(pair) => (pair.0, pair.1),
            Err(e) => {
                warn!(%e, "plain accept failed");
                return;
            }
        };
        let state = state.clone();
        let stats = state.stats.clone();
        state.stats.active_connections.fetch_add(1, Ordering::Relaxed);
        tokio::spawn(async move {
            let svc = Handler {
                state,
                peer,
                proto: "http",
            };
            if let Err(e) = hyper_util::server::conn::auto::Builder::new(
                hyper_util::rt::TokioExecutor::new(),
            )
            .serve_connection_with_upgrades(TokioIo::new(stream), svc)
            .await
            {
                debug!(%e, "plain connection ended");
            }
            stats.active_connections.fetch_sub(1, Ordering::Relaxed);
        });
    }
}

/// Serve HTTPS: TLS-accept each connection, then HTTP/1.1 + HTTP/2 auto.
pub async fn serve_tls(
    listener: TcpListener,
    state: Arc<ProxyState>,
    acceptor: tokio_rustls::TlsAcceptor,
) {
    loop {
        let (stream, peer) = match listener.accept().await {
            Ok(pair) => (pair.0, pair.1),
            Err(e) => {
                warn!(%e, "tls accept failed");
                return;
            }
        };
        let state = state.clone();
        let acceptor = acceptor.clone();
        let stats = state.stats.clone();
        state.stats.active_connections.fetch_add(1, Ordering::Relaxed);
        tokio::spawn(async move {
            let tls = match acceptor.accept(stream).await {
                Ok(t) => t,
                Err(e) => {
                    debug!(%e, %peer, "tls handshake failed");
                    stats.active_connections.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
            };
            let svc = Handler {
                state,
                peer,
                proto: "https",
            };
            if let Err(e) = hyper_util::server::conn::auto::Builder::new(
                hyper_util::rt::TokioExecutor::new(),
            )
            .serve_connection_with_upgrades(TokioIo::new(tls), svc)
            .await
            {
                debug!(%e, %peer, "tls connection ended");
            }
            stats.active_connections.fetch_sub(1, Ordering::Relaxed);
        });
    }
}

struct Handler {
    state: Arc<ProxyState>,
    peer: SocketAddr,
    proto: &'static str,
}

impl hyper::service::Service<Request<Incoming>> for Handler {
    type Response = Response<ProxyBody>;
    type Error = std::convert::Infallible;
    type Future =
        Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn call(&self, req: Request<Incoming>) -> Self::Future {
        let state = self.state.clone();
        let peer = self.peer;
        let proto = self.proto;
        Box::pin(async move { Ok(handle_request(state, peer, proto, req).await) })
    }
}
/// Response body shared by every path. All variants error with `io::Error`.
pub enum ProxyBody {
    /// Pass-through of the upstream body, with telemetry on drop.
    Plain(RespBody),
    /// Streaming compressed view.
    Compressed(CompressedBody<EncStream>),
    /// Static bytes (error responses, 101 handshake).
    Static(OnceBody),
}

impl http_body::Body for ProxyBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        match self.get_mut() {
            ProxyBody::Plain(b) => Pin::new(b).poll_frame(cx),
            ProxyBody::Compressed(b) => Pin::new(b).poll_frame(cx),
            ProxyBody::Static(b) => Pin::new(b).poll_frame(cx),
        }
    }
}

/// Upstream body wrapper: forwards frames, counts bytes, and reports
/// telemetry exactly once — when dropped, after hyper finishes sending.
pub struct RespBody {
    inner: Incoming,
    domain: String,
    stats: Arc<ProxyStats>,
    compressed: bool,
    counted: Arc<AtomicU64>,
}

impl http_body::Body for RespBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        match Pin::new(&mut self.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    self.counted.fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(std::io::Error::other(e)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for RespBody {
    fn drop(&mut self) {
        self.stats
            .request_done(&self.domain, self.counted.load(Ordering::Relaxed), self.compressed);
    }
}

/// One-shot static body for error responses and the 101 handshake.
pub struct OnceBody {
    bytes: Bytes,
    sent: bool,
}

impl OnceBody {
    pub fn new(bytes: Bytes) -> Self {
        Self { bytes, sent: false }
    }
}

impl http_body::Body for OnceBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        if self.sent {
            return Poll::Ready(None);
        }
        self.sent = true;
        Poll::Ready(Some(Ok(Frame::data(self.bytes.clone()))))
    }
}
/// Route one request. Never panics; upstream failures become 502s.
async fn handle_request(
    state: Arc<ProxyState>,
    peer: SocketAddr,
    proto: &'static str,
    req: Request<Incoming>,
) -> Response<ProxyBody> {
    // Tunnel routes (/t/<name>/...) and the agent endpoint bypass host routing.
    let path = req.uri().path().to_string();
    if let Some(rest) = rest_of(&path, "/t/") {
        let (name, remainder) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        return match crate::tunnel::handle_tunnel_request(
            &state.tunnels,
            name,
            remainder,
            req,
        )
        .await
        {
            Ok(resp) => resp,
            Err(e) => {
                warn!(%e, name, "tunnel request failed");
                state.stats.error_5xx(name);
                static_response(StatusCode::BAD_GATEWAY, "tunnel error")
            }
        };
    }
    if path == "/_tunnel/agent" && is_upgrade_request(&req) {
        return handle_agent_ws(state, req).await;
    }

    let host = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(route) = state.cfg.route_for_host(host) else {
        return static_response(StatusCode::NOT_FOUND, "no route for this host");
    };
    let domain = route.domain.clone();
    let upstream = route.upstream.clone();

    if is_upgrade_request(&req) {
        return forward_upgrade(Arc::clone(&state), peer, proto, req, &upstream, &domain).await;
    }
    match forward_http(Arc::clone(&state), peer, proto, req, &upstream, &domain).await {
        Ok(resp) => resp,
        Err(e) => {
            let fails = state.stats.upstream_failure(&upstream);
            warn!(%e, upstream, consecutive_failures = fails, "upstream request failed");
            state.stats.error_5xx(&domain);
            static_response(StatusCode::BAD_GATEWAY, "upstream request failed")
        }
    }
}

/// If `path` starts with `prefix`, return the remainder; else `None`.
fn rest_of<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    path.strip_prefix(prefix)
}

/// Accept an agent WebSocket at `/_tunnel/agent` and hand it to the tunnel
/// runner. The HTTP response is a formality: the connection is upgraded.
async fn handle_agent_ws(state: Arc<ProxyState>, req: Request<Incoming>) -> Response<ProxyBody> {
    tracing::debug!("agent ws upgrade requested");
    // The WS handshake must complete at the HTTP layer: hyper sends the 101
    // (with Sec-WebSocket-Accept), then the raw IO is handed off and the
    // tungstenite stream starts at from_raw_socket (no second handshake).
    let Some(key) = req
        .headers()
        .get(http::header::SEC_WEBSOCKET_KEY)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
    else {
        return static_response(StatusCode::BAD_REQUEST, "missing sec-websocket-key");
    };
    let upgraded = hyper::upgrade::on(req);
    let accept =
        tokio_tungstenite::tungstenite::handshake::derive_accept_key(key.as_bytes());
    let registry = state.tunnels.clone();
    let token = state.cfg.tunnel.token.clone();
    tokio::spawn(async move {
        let upgraded = match upgraded.await {
            Ok(u) => u,
            Err(e) => {
                tracing::warn!(%e, "agent ws upgrade failed");
                return;
            }
        };
        let io = TokioIo::new(upgraded);
        let ws = tokio_tungstenite::WebSocketStream::from_raw_socket(
            io,
            tokio_tungstenite::tungstenite::protocol::Role::Server,
            None,
        )
        .await;
        crate::tunnel::run_agent_socket(ws, registry, &token).await;
    });
    let mut resp = Response::new(ProxyBody::Static(OnceBody::new(Bytes::new())));
    *resp.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    resp.headers_mut()
        .insert(http::header::UPGRADE, HeaderValue::from_static("websocket"));
    resp.headers_mut()
        .insert(http::header::CONNECTION, HeaderValue::from_static("Upgrade"));
    match HeaderValue::from_str(&accept) {
        Ok(v) => {
            resp.headers_mut()
                .insert(http::header::SEC_WEBSOCKET_ACCEPT, v);
        }
        Err(_) => return static_response(StatusCode::BAD_REQUEST, "bad accept key"),
    }
    resp
}

/// WebSocket-style upgrade: HTTP/1.1 + `Upgrade` + `Connection: upgrade`.
fn is_upgrade_request(req: &Request<Incoming>) -> bool {
    if req.version() != hyper::Version::HTTP_11 {
        return false;
    }
    let has_upgrade = req.headers().contains_key(UPGRADE);
    let conn_upgrades = req
        .headers()
        .get(CONNECTION)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.to_ascii_lowercase().contains("upgrade"))
        .unwrap_or(false);
    has_upgrade && conn_upgrades
}
/// Tunnel an upgraded connection: forward the request head, then copy bytes
/// bidirectionally. Compression never touches this path.
async fn forward_upgrade(
    state: Arc<ProxyState>,
    peer: SocketAddr,
    proto: &str,
    req: Request<Incoming>,
    upstream: &str,
    domain: &str,
) -> Response<ProxyBody> {
    // Snapshot what we need before `req` is consumed by the upgrade.
    let method = req.method().clone();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|v| v.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let original_host = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let mut headers = req.headers().clone();
    let upgraded = hyper::upgrade::on(req);

    let Some(end) = parse_upstream(upstream) else {
        return static_response(StatusCode::BAD_GATEWAY, "bad upstream");
    };
    let Ok(mut tcp) = TcpStream::connect((end.host.as_str(), end.port)).await else {
        let fails = state.stats.upstream_failure(upstream);
        warn!(upstream, consecutive_failures = fails, "upgrade tunnel connect failed");
        state.stats.error_5xx(domain);
        return static_response(StatusCode::BAD_GATEWAY, "upstream unreachable");
    };
    let Ok(upgraded) = upgraded.await else {
        return static_response(StatusCode::BAD_GATEWAY, "upgrade failed");
    };
    let mut upgraded = TokioIo::new(upgraded);

    // Rebuild the request head for the tunnel (keep `upgrade` itself).
    headers.retain(|k, _| !HOP_BY_HOP.contains(&k.as_str()) || k == "upgrade");
    let authority = format!("{}:{}", end.host, end.port);
    if let Ok(v) = HeaderValue::from_str(&authority) {
        headers.insert(HOST, v);
    }
    append_xff(&mut headers, peer.ip());
    if let Ok(v) = HeaderValue::from_str(proto) {
        headers.insert("x-forwarded-proto", v);
    }
    if let Ok(v) = HeaderValue::from_str(&original_host) {
        headers.insert("x-forwarded-host", v);
    }

    let mut head = format!("{method} {path_and_query} HTTP/1.1\r\n");
    for (k, v) in headers.iter() {
        if let Ok(v) = v.to_str() {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("\r\n");
    if tcp.write_all(head.as_bytes()).await.is_err() {
        return static_response(StatusCode::BAD_GATEWAY, "upstream write failed");
    }

    state.stats.websocket_upgrade(domain);
    state.stats.upstream_success(upstream);
    tokio::spawn(async move {
        let _ = copy_bidirectional(&mut upgraded, &mut tcp).await;
    });

    let mut resp = Response::new(ProxyBody::Static(OnceBody {
        bytes: Bytes::new(),
        sent: false,
    }));
    *resp.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    resp
}

struct UpstreamEnds {
    host: String,
    port: u16,
}

fn parse_upstream(upstream: &str) -> Option<UpstreamEnds> {
    let uri: http::Uri = upstream.parse().ok()?;
    let host = uri.host()?.to_string();
    let port = uri.port_u16().unwrap_or(if uri.scheme_str() == Some("https") {
        443
    } else {
        80
    });
    Some(UpstreamEnds { host, port })
}
/// Normal HTTP forwarding through the pooled client.
async fn forward_http(
    state: Arc<ProxyState>,
    peer: SocketAddr,
    proto: &str,
    req: Request<Incoming>,
    upstream: &str,
    domain: &str,
) -> Result<Response<ProxyBody>, BoxError> {
    let Some(end) = parse_upstream(upstream) else {
        return Err("bad upstream".into());
    };
    let uri: http::Uri = upstream.parse().expect("upstream validated at config load");
    let base = uri.path().trim_end_matches('/');
    let original = req.uri().path_and_query().map(|v| v.as_str()).unwrap_or("/");
    let scheme = uri.scheme_str().unwrap_or("http");
    let new_uri = format!("{scheme}://{}:{}{base}{original}", end.host, end.port);

    let method = req.method().clone();
    let accept_encoding = req
        .headers()
        .get(ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let original_host = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);

    let mut builder = http::Request::builder()
        .method(method.clone())
        .uri(&new_uri);
    {
        let out = builder.headers_mut().ok_or("request builder missing headers")?;
        for (k, v) in req.headers() {
            if !HOP_BY_HOP.contains(&k.as_str()) {
                out.append(k.clone(), v.clone());
            }
        }
        append_xff(out, peer.ip());
        if let Ok(v) = HeaderValue::from_str(proto) {
            out.insert("x-forwarded-proto", v);
        }
        if let Some(h) = original_host {
            if let Ok(v) = HeaderValue::from_str(&h) {
                out.insert("x-forwarded-host", v);
            }
        }
    }
    let client_req = builder.body(req.into_body())?;

    let upstream_resp = state.client.request(client_req).await?;
    state.stats.upstream_success(upstream);

    let status = upstream_resp.status();
    let mut resp_headers = upstream_resp.headers().clone();
    let mut plain = RespBody {
        inner: upstream_resp.into_body(),
        domain: domain.to_string(),
        stats: state.stats.clone(),
        compressed: false,
        counted: Arc::new(AtomicU64::new(0)),
    };

    // Compression decision: client Accept-Encoding x config policy.
    let accepted = accept_encoding
        .as_deref()
        .map(compression::parse_accept_encoding)
        .unwrap_or_default();
    let chosen = if compression::should_compress(
        &method,
        status,
        &resp_headers,
        &state.cfg.compression,
    ) {
        compression::negotiate(&accepted, &state.cfg.compression)
    } else {
        None
    };

    let body = match chosen {
        Some(enc) => {
            compression::apply_compression_headers(&mut resp_headers, enc);
            plain.compressed = true;
            ProxyBody::Compressed(CompressedBody::new(make_encoder(
                plain,
                enc,
                &state.cfg.compression,
            )))
        }
        None => ProxyBody::Plain(plain),
    };

    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    *resp.headers_mut() = resp_headers;
    Ok(resp)
}

/// Reads upstream frames as a buffered async reader for the encoders.
pub struct BodyReader {
    body: RespBody,
    buf: BytesMut,
    eof: bool,
}

impl AsyncRead for BodyReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        loop {
            if !self.buf.is_empty() {
                let n = buf.remaining().min(self.buf.len());
                let chunk = self.buf.split_to(n);
                buf.put_slice(&chunk);
                return Poll::Ready(Ok(()));
            }
            if self.eof {
                return Poll::Ready(Ok(()));
            }
            match Pin::new(&mut self.body).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        if !data.is_empty() {
                            self.buf.extend_from_slice(&data);
                        }
                    }
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Err(e)),
                Poll::Ready(None) => self.eof = true,
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl tokio::io::AsyncBufRead for BodyReader {
    fn poll_fill_buf(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<std::io::Result<&[u8]>> {
        let this = self.get_mut();
        loop {
            if !this.buf.is_empty() {
                return Poll::Ready(Ok(&this.buf[..]));
            }
            if this.eof {
                return Poll::Ready(Ok(&[]));
            }
            match Pin::new(&mut this.body).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        if !data.is_empty() {
                            this.buf.extend_from_slice(&data);
                        }
                    }
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Err(e)),
                Poll::Ready(None) => this.eof = true,
                Poll::Pending => return Poll::Pending,
            }
        }
    }

    fn consume(self: Pin<&mut Self>, amt: usize) {
        self.get_mut().buf.advance(amt);
    }
}

/// Concrete encoder selector: avoids boxing `dyn AsyncRead`.
/// Encoders are boxed because Brotli's internal buffer is ~5.7KB.
pub enum EncStream {
    Br(Box<async_compression::tokio::bufread::BrotliEncoder<BodyReader>>),
    Gz(Box<async_compression::tokio::bufread::GzipEncoder<BodyReader>>),
    Zs(Box<async_compression::tokio::bufread::ZstdEncoder<BodyReader>>),
}

impl AsyncRead for EncStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match &mut *self {
            EncStream::Br(e) => Pin::new(e.as_mut()).poll_read(cx, buf),
            EncStream::Gz(e) => Pin::new(e.as_mut()).poll_read(cx, buf),
            EncStream::Zs(e) => Pin::new(e.as_mut()).poll_read(cx, buf),
        }
    }
}

fn make_encoder(
    body: RespBody,
    enc: compression::Encoding,
    cfg: &CompressionSection,
) -> EncStream {
    let reader = BodyReader {
        body,
        buf: BytesMut::new(),
        eof: false,
    };
    let level = async_compression::core::Level::Precise(match enc {
        compression::Encoding::Br => cfg.brotli_level as i32,
        compression::Encoding::Gzip => cfg.gzip_level as i32,
        compression::Encoding::Zstd => cfg.zstd_level as i32,
    });
    match enc {
        compression::Encoding::Br => EncStream::Br(Box::new(
            async_compression::tokio::bufread::BrotliEncoder::with_quality(reader, level),
        )),
        compression::Encoding::Gzip => EncStream::Gz(Box::new(
            async_compression::tokio::bufread::GzipEncoder::with_quality(reader, level),
        )),
        compression::Encoding::Zstd => EncStream::Zs(Box::new(
            async_compression::tokio::bufread::ZstdEncoder::with_quality(reader, level),
        )),
    }
}

fn append_xff(headers: &mut HeaderMap, ip: std::net::IpAddr) {
    let existing = headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let value = match existing {
        Some(e) => format!("{e}, {ip}"),
        None => ip.to_string(),
    };
    if let Ok(v) = HeaderValue::from_str(&value) {
        headers.insert("x-forwarded-for", v);
    }
}

fn static_response(status: StatusCode, msg: &str) -> Response<ProxyBody> {
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    let mut resp = Response::new(ProxyBody::Static(OnceBody {
        bytes: Bytes::from(msg.to_string()),
        sent: false,
    }));
    *resp.status_mut() = status;
    *resp.headers_mut() = headers;
    resp
}