//! Intelligence layer: per-route telemetry, upstream health tracking, and
//! a JSON metrics snapshot for `/__proxy/metrics`.
//!
//! Dependency-light: atomics plus two mutex maps. The snapshot is rendered
//! by hand; no external metrics stack.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Default)]
pub struct RouteStats {
    pub requests: AtomicU64,
    pub errors_5xx: AtomicU64,
    pub bytes_up: AtomicU64,
    pub bytes_down: AtomicU64,
    pub compressed_responses: AtomicU64,
    pub websocket_upgrades: AtomicU64,
}

#[derive(Debug, Default)]
struct UpstreamHealth {
    consecutive_failures: u64,
    last_failure_unix: u64,
    total_failures: u64,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Shared proxy state. Cheap to clone; all mutation is interior.
#[derive(Debug, Default)]
pub struct ProxyStats {
    started_unix: u64,
    routes: Mutex<std::collections::HashMap<String, RouteStats>>,
    upstreams: Mutex<std::collections::HashMap<String, UpstreamHealth>>,
    pub total_requests: AtomicU64,
    pub total_compressed: AtomicU64,
    pub active_connections: AtomicU64,
}

impl ProxyStats {
    pub fn new() -> Self {
        Self {
            started_unix: now_unix(),
            ..Default::default()
        }
    }

    fn routes_lock(&self) -> MutexGuard<'_, std::collections::HashMap<String, RouteStats>> {
        self.routes.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn upstreams_lock(&self) -> MutexGuard<'_, std::collections::HashMap<String, UpstreamHealth>> {
        self.upstreams.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run `f` with the (created-on-demand) stats row for `domain`.
    pub fn with_route<T>(&self, domain: &str, f: impl FnOnce(&RouteStats) -> T) -> T {
        let mut routes = self.routes_lock();
        let row = routes.entry(domain.to_string()).or_default();
        f(row)
    }

    /// Record a completed proxied request.
    pub fn request_done(&self, domain: &str, bytes_down: u64, compressed: bool) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.with_route(domain, |row| {
            row.requests.fetch_add(1, Ordering::Relaxed);
            row.bytes_down.fetch_add(bytes_down, Ordering::Relaxed);
            if compressed {
                row.compressed_responses.fetch_add(1, Ordering::Relaxed);
                self.total_compressed.fetch_add(1, Ordering::Relaxed);
            }
        });
    }

    /// Record a 5xx for `domain`.
    pub fn error_5xx(&self, domain: &str) {
        self.with_route(domain, |row| {
            row.errors_5xx.fetch_add(1, Ordering::Relaxed);
        });
    }

    /// Record a websocket upgrade for `domain`.
    pub fn websocket_upgrade(&self, domain: &str) {
        self.with_route(domain, |row| {
            row.websocket_upgrades.fetch_add(1, Ordering::Relaxed);
        });
    }

    /// Record an upstream failure; returns the new consecutive count.
    pub fn upstream_failure(&self, upstream: &str) -> u64 {
        let mut ups = self.upstreams_lock();
        let h = ups.entry(upstream.to_string()).or_default();
        h.consecutive_failures += 1;
        h.total_failures += 1;
        h.last_failure_unix = now_unix();
        h.consecutive_failures
    }

    /// Record an upstream success; resets the consecutive counter.
    pub fn upstream_success(&self, upstream: &str) {
        let mut ups = self.upstreams_lock();
        if let Some(h) = ups.get_mut(upstream) {
            h.consecutive_failures = 0;
        }
    }

    /// Render the metrics snapshot as JSON.
    pub fn metrics_json(&self) -> String {
        let routes = self.routes_lock();
        let ups = self.upstreams_lock();

        let mut route_lines: Vec<String> = Vec::new();
        for (domain, stats) in routes.iter() {
            route_lines.push(format!(
                "    {}: {{\"requests\": {}, \"errors_5xx\": {}, \"bytes_up\": {}, \"bytes_down\": {}, \"compressed_responses\": {}, \"websocket_upgrades\": {}}}",
                json_str(domain),
                stats.requests.load(Ordering::Relaxed),
                stats.errors_5xx.load(Ordering::Relaxed),
                stats.bytes_up.load(Ordering::Relaxed),
                stats.bytes_down.load(Ordering::Relaxed),
                stats.compressed_responses.load(Ordering::Relaxed),
                stats.websocket_upgrades.load(Ordering::Relaxed),
            ));
        }
        let mut upstream_lines: Vec<String> = Vec::new();
        for (upstream, h) in ups.iter() {
            upstream_lines.push(format!(
                "    {}: {{\"consecutive_failures\": {}, \"total_failures\": {}, \"last_failure_unix\": {}}}",
                json_str(upstream),
                h.consecutive_failures,
                h.total_failures,
                h.last_failure_unix,
            ));
        }

        let mut out = String::new();
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"started_unix\": {},\n  \"total_requests\": {},\n  \"total_compressed\": {},\n  \"active_connections\": {},",
            self.started_unix,
            self.total_requests.load(Ordering::Relaxed),
            self.total_compressed.load(Ordering::Relaxed),
            self.active_connections.load(Ordering::Relaxed),
        );
        out.push_str("  \"routes\": [\n");
        out.push_str(&route_lines.join(",\n"));
        out.push_str("\n  ],\n");
        out.push_str("  \"upstreams\": [\n");
        out.push_str(&upstream_lines.join(",\n"));
        out.push_str("\n  ]\n");
        out.push_str("}\n");
        out
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}