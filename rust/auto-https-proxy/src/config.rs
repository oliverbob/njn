//! TOML configuration parsing and validation.
//!
//! One struct per TOML section; [`Config::load`] parses then validates.
//! Validation is eager and total: a bad config must never reach the runtime.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

/// Top-level config file.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub acme: AcmeSection,
    #[serde(default)]
    pub server: ServerSection,
    #[serde(default)]
    pub compression: CompressionSection,
    #[serde(default)]
    pub tunnel: TunnelSection,
    pub routes: Vec<Route>,
}

/// frp-style reverse tunnels. Agents authenticate with `token`; empty
/// token disables tunnel registration entirely.
#[derive(Debug, Clone, Deserialize)]
pub struct TunnelSection {
    #[serde(default)]
    pub token: String,
}

impl Default for TunnelSection {
    fn default() -> Self {
        Self {
            token: std::env::var("AHP_TUNNEL_TOKEN").unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AcmeSection {
    pub email: String,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: String,
    /// false = Let's Encrypt staging, true = production.
    #[serde(default)]
    pub production: bool,
}

impl Default for AcmeSection {
    fn default() -> Self {
        Self {
            email: String::new(),
            cache_dir: default_cache_dir(),
            production: false,
        }
    }
}

fn default_cache_dir() -> String {
    "./acme_cache".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerSection {
    #[serde(default = "default_http_port")]
    pub http_port: u16,
    #[serde(default = "default_https_port")]
    pub https_port: u16,
}

impl Default for ServerSection {
    fn default() -> Self {
        Self {
            http_port: default_http_port(),
            https_port: default_https_port(),
        }
    }
}

fn default_http_port() -> u16 {
    80
}
fn default_https_port() -> u16 {
    443
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompressionSection {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Priority order when the client accepts multiple encodings.
    #[serde(default = "default_algorithms")]
    pub algorithms: Vec<String>,
    #[serde(default = "default_min_size")]
    pub min_size_bytes: usize,
    #[serde(default = "default_brotli_level")]
    pub brotli_level: u8,
    #[serde(default = "default_gzip_level")]
    pub gzip_level: u8,
    #[serde(default = "default_zstd_level")]
    pub zstd_level: u8,
    #[serde(default = "default_compressible_types")]
    pub compressible_types: Vec<String>,
}

fn default_true() -> bool {
    true
}
fn default_algorithms() -> Vec<String> {
    vec!["br".into(), "gzip".into(), "zstd".into()]
}
fn default_min_size() -> usize {
    512
}
fn default_brotli_level() -> u8 {
    4
}
fn default_gzip_level() -> u8 {
    6
}
fn default_zstd_level() -> u8 {
    3
}
fn default_compressible_types() -> Vec<String> {
    vec![
        "text/".into(),
        "application/json".into(),
        "application/javascript".into(),
        "application/xml".into(),
        "application/wasm".into(),
        "image/svg+xml".into(),
    ]
}

impl Default for CompressionSection {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            algorithms: default_algorithms(),
            min_size_bytes: default_min_size(),
            brotli_level: default_brotli_level(),
            gzip_level: default_gzip_level(),
            zstd_level: default_zstd_level(),
            compressible_types: default_compressible_types(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Route {
    pub domain: String,
    pub upstream: String,
}

impl Config {
    /// Parse a config file, then validate it completely.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Config = toml::from_str(&text)
            .with_context(|| format!("parsing config {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Full validation: routes, domains, upstreams, compression levels.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(!self.routes.is_empty(), "config has no [[routes]]");

        let mut seen = HashSet::new();
        for route in &self.routes {
            anyhow::ensure!(
                !route.domain.is_empty(),
                "route with empty domain has upstream {}",
                route.upstream
            );
            anyhow::ensure!(
                route.domain == route.domain.to_lowercase(),
                "domain '{}' must be lowercase",
                route.domain
            );
            anyhow::ensure!(
                !route.domain.chars().any(char::is_whitespace),
                "domain '{}' contains whitespace",
                route.domain
            );
            anyhow::ensure!(
                seen.insert(route.domain.clone()),
                "duplicate domain '{}' in routes",
                route.domain
            );
            let uri = route
                .upstream
                .parse::<hyper::Uri>()
                .with_context(|| format!("upstream '{}' is not a valid URI", route.upstream))?;
            let scheme = uri
                .scheme_str()
                .with_context(|| format!("upstream '{}' has no scheme", route.upstream))?;
            anyhow::ensure!(
                scheme == "http" || scheme == "https",
                "upstream '{}' has unsupported scheme '{scheme}'",
                route.upstream
            );
            anyhow::ensure!(
                uri.host().is_some(),
                "upstream '{}' has no host",
                route.upstream
            );
        }

        anyhow::ensure!(
            self.compression.brotli_level <= 11,
            "brotli_level {} out of range 0..=11",
            self.compression.brotli_level
        );
        anyhow::ensure!(
            self.compression.gzip_level <= 9,
            "gzip_level {} out of range 0..=9",
            self.compression.gzip_level
        );
        anyhow::ensure!(
            (1..=22).contains(&self.compression.zstd_level),
            "zstd_level {} out of range 1..=22",
            self.compression.zstd_level
        );
        for algo in &self.compression.algorithms {
            anyhow::ensure!(
                matches!(algo.as_str(), "br" | "gzip" | "zstd"),
                "unknown compression algorithm '{algo}'"
            );
        }
        Ok(())
    }

    /// Unique domains across all routes, in config order.
    pub fn domains(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for r in &self.routes {
            if !out.contains(&r.domain.as_str()) {
                out.push(r.domain.as_str());
            }
        }
        out
    }

    /// Look up the upstream for a Host header value (port stripped).
    pub fn route_for_host(&self, host: &str) -> Option<&Route> {
        let host = host.split(':').next().unwrap_or(host);
        self.routes.iter().find(|r| r.domain.eq_ignore_ascii_case(host))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_cfg(text: &str) -> TempCfg {
        use std::sync::atomic::{AtomicU32, Ordering};
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("ahp-test-{}-{}.toml", std::process::id(), n));
        std::fs::write(&path, text).unwrap();
        TempCfg(path)
    }
    struct TempCfg(std::path::PathBuf);
    impl Drop for TempCfg {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const GOOD: &str = r#"
[acme]
email = "admin@example.com"

[[routes]]
domain = "app.example.com"
upstream = "http://127.0.0.1:3000"
"#;

    #[test]
    fn parses_good_config() {
        let f = write_cfg(GOOD);
        let cfg = Config::load(&f.0).unwrap();
        assert_eq!(cfg.routes.len(), 1);
        assert_eq!(cfg.routes[0].domain, "app.example.com");
        assert!(cfg.compression.enabled);
        assert_eq!(cfg.compression.min_size_bytes, 512);
    }

    #[test]
    fn rejects_empty_routes() {
        let f = write_cfg("[acme]\nemail = \"a@b.c\"\n");
        assert!(Config::load(&f.0).is_err());
    }

    #[test]
    fn rejects_bad_upstream() {
        let f = write_cfg(
            r#"
[[routes]]
domain = "a.example.com"
upstream = "not a uri at all"
"#,
        );
        assert!(Config::load(&f.0).is_err());
    }

    #[test]
    fn rejects_duplicate_and_uppercase_domains() {
        let dup = r#"
[[routes]]
domain = "a.example.com"
upstream = "http://127.0.0.1:1"
[[routes]]
domain = "a.example.com"
upstream = "http://127.0.0.1:2"
"#;
        let f = write_cfg(dup);
        assert!(Config::load(&f.0).is_err());

        let upper = r#"
[[routes]]
domain = "A.Example.com"
upstream = "http://127.0.0.1:1"
"#;
        let f = write_cfg(upper);
        assert!(Config::load(&f.0).is_err());
    }

    #[test]
    fn rejects_out_of_range_levels() {
        let bad = r#"
[compression]
brotli_level = 12
[[routes]]
domain = "a.example.com"
upstream = "http://127.0.0.1:1"
"#;
        let f = write_cfg(bad);
        assert!(Config::load(&f.0).is_err());
    }

    #[test]
    fn host_lookup_strips_port_and_is_case_insensitive() {
        let f = write_cfg(GOOD);
        let cfg = Config::load(&f.0).unwrap();
        assert!(cfg.route_for_host("app.example.com:443").is_some());
        assert!(cfg.route_for_host("APP.example.com").is_some());
        assert!(cfg.route_for_host("nope.example.com").is_none());
    }
}