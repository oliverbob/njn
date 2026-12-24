//! sophia-pdns — PowerDNS API client (the DNS half of the all-in-one edge).
//!
//! Mirrors the PowerDNS integration used by ginto.ai's `HostingController`
//! (`/api/v1/servers/localhost/zones[...]` with `X-API-Key` auth) so the rust
//! stack can manage zones/records directly, without ginto.ai at runtime. This is
//! the building block for replacing the Caddy+PowerDNS+proxy+tunnel stack with a
//! single rust service.
//!
//! Config (env):
//!   POWERDNS_API_URL   base url, default http://127.0.0.1:8081/api/v1
//!   POWERDNS_API_KEY   API key (required for writes)

use serde::{Deserialize, Serialize};

pub const DEFAULT_API_URL: &str = "http://127.0.0.1:8081/api/v1";

/// Connection settings, normally read from the environment.
#[derive(Debug, Clone)]
pub struct Config {
    pub api_url: String,
    pub api_key: String,
}

impl Config {
    /// Read from `POWERDNS_API_URL` / `POWERDNS_API_KEY`.
    pub fn from_env() -> Self {
        Self {
            api_url: std::env::var("POWERDNS_API_URL")
                .unwrap_or_else(|_| DEFAULT_API_URL.to_string()),
            api_key: std::env::var("POWERDNS_API_KEY").unwrap_or_default(),
        }
    }
}

/// A single record (RR) inside an RRset.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RrRecord {
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set: Option<bool>,
}

/// One RRset: all records of one type for one name.
#[derive(Debug, Clone, Deserialize)]
pub struct Rrset {
    pub name: String,
    #[serde(rename = "type")]
    pub rtype: String,
    pub ttl: u32,
    #[serde(default)]
    pub records: Vec<RrRecord>,
}

/// A DNS zone (subset of the PowerDNS zone object).
#[derive(Debug, Clone, Deserialize)]
pub struct Zone {
    pub name: String,
    #[serde(default)]
    pub rrsets: Vec<Rrset>,
}

/// An RRset mutation sent to the API (changetype REPLACE / DELETE / ...).
#[derive(Debug, Serialize)]
struct RrsetChange<'a> {
    name: &'a str,
    #[serde(rename = "type")]
    rtype: &'a str,
    ttl: u32,
    changetype: &'static str,
    records: Vec<RrRecord>,
}

fn ensure_dot(s: &str) -> String {
    if s.ends_with('.') {
        s.to_string()
    } else {
        format!("{s}.")
    }
}

/// Thin synchronous PowerDNS API client.
pub struct Client {
    cfg: Config,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(cfg: Config) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(15))
            .build();
        Self { cfg, agent }
    }

    pub fn from_env() -> Self {
        Self::new(Config::from_env())
    }

    fn url(&self, path: &str) -> String {
        format!("{}/{}", self.cfg.api_url.trim_end_matches('/'), path)
    }

    fn api_get(&self, path: &str) -> anyhow::Result<ureq::Response> {
        let mut req = self.agent.get(&self.url(path));
        if !self.cfg.api_key.is_empty() {
            req = req.set("X-API-Key", &self.cfg.api_key);
        }
        Ok(req.call()?)
    }

    fn api_patch(&self, path: &str, body: &serde_json::Value) -> anyhow::Result<ureq::Response> {
        let mut req = self.agent.patch(&self.url(path));
        if !self.cfg.api_key.is_empty() {
            req = req.set("X-API-Key", &self.cfg.api_key);
        }
        Ok(req.send_json(body)?)
    }

    /// List all zones the server hosts.
    pub fn list_zones(&self) -> anyhow::Result<Vec<Zone>> {
        Ok(self.api_get("servers/localhost/zones")?.into_json()?)
    }

    /// Fetch one zone (with its RRsets).
    pub fn get_zone(&self, zone: &str) -> anyhow::Result<Zone> {
        let path = format!("servers/localhost/zones/{}.", zone.trim_end_matches('.'));
        Ok(self.api_get(&path)?.into_json()?)
    }

    /// List the RRsets of one zone.
    pub fn list_records(&self, zone: &str) -> anyhow::Result<Vec<Rrset>> {
        Ok(self.get_zone(zone)?.rrsets)
    }

    /// Create or replace one RRset (REPLACE changetype).
    pub fn upsert_record(
        &self,
        zone: &str,
        name: &str,
        rtype: &str,
        ttl: u32,
        content: &str,
    ) -> anyhow::Result<()> {
        let change = RrsetChange {
            name: &ensure_dot(name),
            rtype,
            ttl,
            changetype: "REPLACE",
            records: vec![RrRecord { content: content.to_string(), disabled: None, set: None }],
        };
        self.send_rrsets(zone, &[change])
    }

    /// Delete an RRset (DELETE changetype).
    pub fn delete_record(&self, zone: &str, name: &str, rtype: &str) -> anyhow::Result<()> {
        let change = RrsetChange {
            name: &ensure_dot(name),
            rtype,
            ttl: 0,
            changetype: "DELETE",
            records: vec![],
        };
        self.send_rrsets(zone, &[change])
    }

    fn send_rrsets(&self, zone: &str, changes: &[RrsetChange]) -> anyhow::Result<()> {
        let body = serde_json::json!({ "rrsets": changes });
        let path = format!("servers/localhost/zones/{}.", zone.trim_end_matches('.'));
        self.api_patch(&path, &body)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Env-driven DNS hooks used by the tunnel server (sophia-frps / goldtnl).
// Off unless SOPHIA_DNS_ENABLED is set, so existing behaviour is unchanged.
//   SOPHIA_DNS_ENABLED  1/true/yes/on
//   SOPHIA_DNS_ZONE     base zone, e.g. silverqueen.pro
//   SOPHIA_DNS_TARGET   value the record points at (VPS/edge IP or hostname)
//   POWERDNS_API_URL / POWERDNS_API_KEY  (as above)
// ---------------------------------------------------------------------------

fn env_flag(k: &str) -> bool {
    matches!(
        std::env::var(k).ok().as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// True when the tunnel server should manage DNS records.
pub fn dns_enabled() -> bool {
    env_flag("SOPHIA_DNS_ENABLED")
}

fn dns_parts() -> Option<(String, String)> {
    let zone = std::env::var("SOPHIA_DNS_ZONE").ok()?;
    let target = std::env::var("SOPHIA_DNS_TARGET").ok()?;
    if zone.is_empty() || target.is_empty() {
        return None;
    }
    Some((zone, target))
}

/// Upsert an A record `<sub>.<zone>` -> `$SOPHIA_DNS_TARGET`. No-op if disabled.
pub fn sync_record_for(sub: &str) {
    if !dns_enabled() {
        return;
    }
    let (zone, target) = match dns_parts() {
        Some(p) => p,
        None => return,
    };
    let name = format!("{sub}.{zone}");
    let c = Client::from_env();
    match c.upsert_record(&zone, &name, "A", 300, &target) {
        Ok(()) => eprintln!("[pdns] upsert {name} A {target}"),
        Err(e) => eprintln!("[pdns] upsert {name} failed: {e:#}"),
    }
}

/// Delete the A record `<sub>.<zone>`. No-op if disabled.
pub fn remove_record_for(sub: &str) {
    if !dns_enabled() {
        return;
    }
    let (zone, _) = match dns_parts() {
        Some(p) => p,
        None => return,
    };
    let name = format!("{sub}.{zone}");
    let c = Client::from_env();
    match c.delete_record(&zone, &name, "A") {
        Ok(()) => eprintln!("[pdns] delete {name}"),
        Err(e) => eprintln!("[pdns] delete {name} failed: {e:#}"),
    }
}