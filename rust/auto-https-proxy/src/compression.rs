//! Response compression: Accept-Encoding negotiation, bypass rules, and a
//! streaming encoder body. One engine (async-compression), no tower layer.
//!
//! Bypass rules (never compress when any holds):
//! - compression disabled in config
//! - client accepts none of the configured encodings (or q=0 / identity only)
//! - upstream already set Content-Encoding (no double compression)
//! - status 1xx / 204 / 304, or request method HEAD
//! - Content-Type is text/event-stream, or not in compressible_types
//! - known Content-Length < min_size_bytes
//! - Cache-Control contains no-transform

use bytes::{Bytes, BytesMut};
use http::header::{CACHE_CONTROL, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, ETAG, VARY};
use http::{HeaderMap, HeaderValue, Method, StatusCode};
use http_body::Frame;
use tokio::io::AsyncRead;

use crate::config::CompressionSection;

/// Compression algorithms we can emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Br,
    Gzip,
    Zstd,
}

impl Encoding {
    pub fn as_str(self) -> &'static str {
        match self {
            Encoding::Br => "br",
            Encoding::Gzip => "gzip",
            Encoding::Zstd => "zstd",
        }
    }

    fn from_token(token: &str) -> Option<Encoding> {
        match token {
            "br" => Some(Encoding::Br),
            "gzip" => Some(Encoding::Gzip),
            "x-gzip" => Some(Encoding::Gzip),
            "zstd" => Some(Encoding::Zstd),
            _ => None,
        }
    }
}

/// One parsed Accept-Encoding entry with a non-zero quality.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptEntry {
    pub encoding: Encoding,
    pub quality: f32,
}

/// Parse an Accept-Encoding header. Drops unknown tokens, `identity`, and
/// `q=0` entries. Result is in header order (caller applies policy).
pub fn parse_accept_encoding(header: &str) -> Vec<AcceptEntry> {
    let mut out = Vec::new();
    for part in header.split(',') {
        let mut pieces = part.split(';');
        let token = pieces.next().unwrap_or("").trim().to_ascii_lowercase();
        if token.is_empty() || token == "*" || token == "identity" {
            continue;
        }
        let Some(encoding) = Encoding::from_token(&token) else {
            continue;
        };
        let mut quality = 1.0f32;
        for param in pieces {
            let param = param.trim();
            if let Some(q) = param.strip_prefix("q=") {
                quality = q.trim().parse().unwrap_or(0.0);
            }
        }
        if quality > 0.0 {
            out.push(AcceptEntry { encoding, quality });
        }
    }
    out
}

/// Pick the encoding to use: config priority order wins among the encodings
/// the client accepts. `None` when the client accepts nothing we speak.
pub fn negotiate(accepted: &[AcceptEntry], cfg: &CompressionSection) -> Option<Encoding> {
    for algo in &cfg.algorithms {
        let wanted = Encoding::from_token(algo)?;
        if accepted.iter().any(|a| a.encoding == wanted) {
            return Some(wanted);
        }
    }
    None
}

/// Does this Content-Type value match the compressible-types config?
/// Entries ending in `/` act as prefixes (`text/`); others are exact.
pub fn content_type_is_compressible(content_type: &str, cfg: &CompressionSection) -> bool {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or(content_type)
        .trim()
        .to_ascii_lowercase();
    cfg.compressible_types.iter().any(|rule| {
        let rule = rule.to_ascii_lowercase();
        if let Some(prefix) = rule.strip_suffix('/') {
            base.starts_with(prefix)
        } else {
            base == rule
        }
    })
}

/// Everything except the body-shape checks, decided from headers + method.
/// Returns false when the response must pass through untouched.
pub fn should_compress(
    method: &Method,
    status: StatusCode,
    resp_headers: &HeaderMap<HeaderValue>,
    cfg: &CompressionSection,
) -> bool {
    if !cfg.enabled {
        return false;
    }
    // HEAD and 1xx/204/304 never carry (or must not gain) a body encoding.
    if *method == Method::HEAD || status.is_informational() || status == StatusCode::NO_CONTENT || status == StatusCode::NOT_MODIFIED
    {
        return false;
    }
    // Upstream already encoded: never double-compress.
    if resp_headers.contains_key(CONTENT_ENCODING) {
        return false;
    }
    // no-transform is honored strictly.
    if let Some(cc) = resp_headers.get(CACHE_CONTROL) {
        if cc.to_str().unwrap_or("").contains("no-transform") {
            return false;
        }
    }
    // Known-short bodies are not worth compressing.
    if let Some(len) = resp_headers.get(CONTENT_LENGTH).and_then(|v| v.to_str().ok()) {
        if let Ok(n) = len.parse::<u64>() {
            if (n as usize) < cfg.min_size_bytes {
                return false;
            }
        }
    }
    // SSE and non-compressible MIME types pass through.
    let Some(ct) = resp_headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()) else {
        return false; // no content type: do not guess
    };
    if ct.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("text/event-stream") {
        return false;
    }
    content_type_is_compressible(ct, cfg)
}

/// Rewrite response headers for a compressed response (RFC 9110 §8.4.4 /
/// RFC 7232 §2.3): set Content-Encoding, drop Content-Length, weaken ETag,
/// and add Accept-Encoding to Vary.
pub fn apply_compression_headers(headers: &mut HeaderMap<HeaderValue>, encoding: Encoding) {
    headers.insert(CONTENT_ENCODING, HeaderValue::from_static(encoding.as_str()));
    headers.remove(CONTENT_LENGTH);
    if let Some(etag) = headers.get(ETAG).and_then(|v| v.to_str().ok()).map(str::to_owned) {
        let weak = if etag.starts_with("W/") { etag } else { format!("W/{etag}") };
        headers.insert(ETAG, HeaderValue::from_str(&weak).unwrap_or_else(|_| HeaderValue::from_static("W/\"\"")));
    }
    let vary = headers
        .get(VARY)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .unwrap_or_default();
    if vary.is_empty() {
        headers.insert(VARY, HeaderValue::from_static("Accept-Encoding"));
    } else if !vary.to_ascii_lowercase().contains("accept-encoding") {
        let merged = format!("{vary}, Accept-Encoding");
        if let Ok(v) = HeaderValue::from_str(&merged) {
            headers.insert(VARY, v);
        }
    }
}

/// Body that streams an encoded view of an inner async reader.
pub struct CompressedBody<R> {
    inner: R,
    buf: BytesMut,
    done: bool,
}

impl<R> CompressedBody<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            buf: BytesMut::new(),
            done: false,
        }
    }
}

impl<R: Unpin + AsyncRead + Send + 'static> http_body::Body for CompressedBody<R> {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.done {
            return std::task::Poll::Ready(None);
        }
        if self.buf.is_empty() {
            let mut tmp = [0u8; 8192];
            let mut read_buf = tokio::io::ReadBuf::new(&mut tmp);
            let polled = std::pin::Pin::new(&mut self.inner).poll_read(cx, &mut read_buf);
            match polled {
                std::task::Poll::Ready(Ok(())) => {
                    let filled = read_buf.filled().len();
                    if filled == 0 {
                        self.done = true;
                        return std::task::Poll::Ready(None);
                    }
                    self.buf.extend_from_slice(&tmp[..filled]);
                }
                std::task::Poll::Ready(Err(e)) => {
                    self.done = true;
                    return std::task::Poll::Ready(Some(Err(e)));
                }
                std::task::Poll::Pending => return std::task::Poll::Pending,
            }
        }
        let take = self.buf.len();
        let chunk = self.buf.split_to(take).freeze();
        std::task::Poll::Ready(Some(Ok(Frame::data(chunk))))
    }

    fn is_end_stream(&self) -> bool {
        self.done && self.buf.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderMap;

    fn cfg() -> CompressionSection {
        CompressionSection::default()
    }

    #[test]
    fn parses_accept_encoding_with_q_values() {
        let parsed = parse_accept_encoding("br;q=0.8, gzip, identity, gzip;q=0, zlib");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].encoding, Encoding::Br);
        assert!((parsed[0].quality - 0.8).abs() < 1e-6);
        assert_eq!(parsed[1].encoding, Encoding::Gzip);
    }

    #[test]
    fn q_zero_and_identity_dropped() {
        assert!(parse_accept_encoding("identity").is_empty());
        assert!(parse_accept_encoding("gzip;q=0").is_empty());
        assert!(parse_accept_encoding("").is_empty());
    }

    #[test]
    fn negotiate_follows_config_priority() {
        let c = cfg();
        let accepted = parse_accept_encoding("gzip, br");
        // config default priority is br, gzip, zstd -> br wins even though
        // the client listed gzip first.
        assert_eq!(negotiate(&accepted, &c), Some(Encoding::Br));
        let only_gzip = parse_accept_encoding("gzip");
        assert_eq!(negotiate(&only_gzip, &c), Some(Encoding::Gzip));
        let none = parse_accept_encoding("webp");
        assert_eq!(negotiate(&none, &c), None);
    }

    #[test]
    fn mime_matching() {
        let c = cfg();
        assert!(content_type_is_compressible("text/html; charset=utf-8", &c));
        assert!(content_type_is_compressible("application/json", &c));
        assert!(content_type_is_compressible("image/svg+xml", &c));
        assert!(!content_type_is_compressible("image/png", &c));
        assert!(!content_type_is_compressible("video/mp4", &c));
    }

    fn headers_with(content_type: Option<&'static str>, content_length: Option<u64>) -> HeaderMap {
        let mut h = HeaderMap::new();
        if let Some(ct) = content_type {
            h.insert(CONTENT_TYPE, HeaderValue::from_static(ct));
        }
        if let Some(n) = content_length {
            h.insert(CONTENT_LENGTH, HeaderValue::from(n));
        }
        h
    }

    #[test]
    fn bypass_rules() {
        let c = cfg();
        let ok = headers_with(Some("application/json"), Some(4096));
        assert!(should_compress(&Method::GET, StatusCode::OK, &ok, &c));

        // HEAD never compresses.
        assert!(!should_compress(&Method::HEAD, StatusCode::OK, &ok, &c));
        // 204/304/1xx never compress.
        assert!(!should_compress(&Method::GET, StatusCode::NO_CONTENT, &ok, &c));
        assert!(!should_compress(&Method::GET, StatusCode::NOT_MODIFIED, &ok, &c));
        assert!(!should_compress(&Method::GET, StatusCode::CONTINUE, &ok, &c));
        // pre-encoded upstream responses pass through.
        let mut pre = ok.clone();
        pre.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        assert!(!should_compress(&Method::GET, StatusCode::OK, &pre, &c));
        // SSE passes through.
        let sse = headers_with(Some("text/event-stream"), Some(4096));
        assert!(!should_compress(&Method::GET, StatusCode::OK, &sse, &c));
        // small bodies pass through.
        let small = headers_with(Some("application/json"), Some(10));
        assert!(!should_compress(&Method::GET, StatusCode::OK, &small, &c));
        // no-transform passes through.
        let mut nt = ok.clone();
        nt.insert(CACHE_CONTROL, HeaderValue::from_static("no-transform"));
        assert!(!should_compress(&Method::GET, StatusCode::OK, &nt, &c));
        // missing content type passes through.
        let bare = headers_with(None, Some(4096));
        assert!(!should_compress(&Method::GET, StatusCode::OK, &bare, &c));
        // disabled config passes through.
        let mut off = c.clone();
        off.enabled = false;
        assert!(!should_compress(&Method::GET, StatusCode::OK, &ok, &off));
    }

    #[test]
    fn header_rewrite_weakens_etag_and_sets_vary() {
        let mut h = HeaderMap::new();
        h.insert(ETAG, HeaderValue::from_static("\"abc123\""));
        h.insert(CONTENT_LENGTH, HeaderValue::from(1234));
        h.insert(VARY, HeaderValue::from_static("Accept"));
        apply_compression_headers(&mut h, Encoding::Br);
        assert_eq!(h[CONTENT_ENCODING], "br");
        assert!(h.get(CONTENT_LENGTH).is_none());
        assert_eq!(h[ETAG], "W/\"abc123\"");
        assert_eq!(h[VARY], "Accept, Accept-Encoding");

        // already-weak etag stays weak, vary not duplicated
        let mut h2 = HeaderMap::new();
        h2.insert(ETAG, HeaderValue::from_static("W/\"x\""));
        h2.insert(VARY, HeaderValue::from_static("accept-encoding"));
        apply_compression_headers(&mut h2, Encoding::Gzip);
        assert_eq!(h2[ETAG], "W/\"x\"");
        assert_eq!(h2[VARY], "accept-encoding");
    }
}