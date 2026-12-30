//! auth.rs — login gate + admin settings for LIVE (sandboxed serving) mode.
//!
//! `.env` (repo root, override with NJN_ENV_FILE) drives everything:
//!   LIVE=true            → every route except /health, /v1/auth/*, the UI
//!                          shell and static assets requires a session token
//!   ACCOUNTS=user:salt:sha1hex,...  → who may log in (digest = sha1(salt+pw))
//!   ADMINS=a,b           → owners: see Local drive, Settings sheet
//!   LOCAL_KEY=           → rotatable key unlocking the Local drive (sandboxd
//!                          enforces it on the fs routes; rotate it here)
//!   ADMIN_TOTP_SECRET=   → base32 TOTP secret (Google Authenticator, RFC 6238)
//!   SOPHIA_ACCESS_KEY=   → rotatable machine-access key (X-Sophia-Access-Key
//!                          header / ?access_key=); re-read from .env on every
//!                          request, so rotating it touches nothing else
//!
//! Sessions are in-memory bearer tokens (X-Sophia-Token header / ?token= for
//! the WS terminal), 12h TTL, refreshed on use. No crates beyond sha1: HMAC,
//! base32 and TOTP are implemented below.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha1::{Digest, Sha1};

const TTL_SECS: u64 = 7 * 24 * 3600; // 7 days, fixed (sessions persist across restarts)

/// Set by main() when the listener binds a non-loopback address: live mode
/// is then mandatory regardless of what .env says, so an exposed server never
/// serves functional routes without a registered session (or the access key).
static FORCE_LIVE: AtomicBool = AtomicBool::new(false);

pub fn force_live() {
    FORCE_LIVE.store(true, Ordering::Relaxed);
}

pub struct Env {
    pub live: bool,
    pub local_key: String,
    pub totp_secret: String,
    pub database_url: String,
    /// OPEN_REGISTRATION — invite codes optional at /register (default: on)
    pub open_registration: bool,
    /// METERING — API-key access + per-key metering (default: off)
    pub metering: bool,
    /// SOPHIA_VOICE — the realtime voice call surface (default: off). The
    /// code ships in the repo; without this key in an untracked .env the
    /// listener and the upgrade path stay dark, so a public checkout of the
    /// tree exposes nothing.
    pub voice: bool,
    /// SOPHIA_ACCESS_KEY — rotatable key for machine callers outside the
    /// logged-in flow (empty = disabled)
    pub access_key: String,
    /// SOPHIA_SSO_SECRET — shared key for the silverqueen.pro SSO bridge
    /// (empty = bridge disabled)
    pub sso_secret: String,
    pub accounts: Vec<(String, String, String)>, // user, salt, digest
    pub admins: Vec<String>,
}

fn env_file() -> PathBuf {
    if let Ok(p) = std::env::var("NJN_ENV_FILE") {
        return PathBuf::from(p);
    }
    std::path::Path::new(".env").to_path_buf()
}

fn truthy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

pub fn current_env() -> Env {
    let path = env_file();
    let mut e = default_env();
    let Ok(text) = std::fs::read_to_string(&path) else {
        if FORCE_LIVE.load(Ordering::Relaxed) {
            return Env { live: true, ..default_env() };
        }
        return default_env();
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let (k, v) = (k.trim(), v.trim().trim_matches('"').trim_matches('\''));
        match k {
            "LIVE" => e.live = truthy(v),
            "LOCAL_KEY" => e.local_key = v.to_string(),
            "ADMIN_TOTP_SECRET" => e.totp_secret = v.to_string(),
            "SOPHIA_ACCESS_KEY" => e.access_key = v.to_string(),
            "SOPHIA_SSO_SECRET" => e.sso_secret = v.to_string(),
            "ACCOUNTS" => {
                for part in v.split(',') {
                    let part = part.trim();
                    if part.is_empty() {
                        continue;
                    }
                    let f: Vec<&str> = part.split(':').collect();
                    if f.len() == 3 {
                        e.accounts.push((f[0].to_string(), f[1].to_string(), f[2].to_string()));
                    }
                }
            }
            "ADMINS" => e.admins = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            "DATABASE_URL" => e.database_url = v.to_string(),
            "OPEN_REGISTRATION" => {
                if !v.trim().is_empty() { e.open_registration = truthy(v); }
            }
            "METERING" => e.metering = truthy(v),
            "SOPHIA_VOICE" => e.voice = truthy(v),
            _ => {}
        }
    }
    // Exposed beyond loopback: live mode is mandatory (see FORCE_LIVE).
    if FORCE_LIVE.load(Ordering::Relaxed) {
        e.live = true;
    }
    e
}

fn default_env() -> Env {
    Env {
        live: false,
        local_key: String::new(),
        totp_secret: String::new(),
        database_url: String::new(),
        open_registration: true, // unset = open (codes optional)
        metering: false,
        voice: false,
        access_key: String::new(),
        sso_secret: String::new(),
        accounts: Vec::new(),
        admins: Vec::new(),
    }
}

/// Rewrite KEY=VALUE in the env file, preserving everything else (atomic).
pub fn env_set(key: &str, value: &str) -> std::io::Result<()> {
    let path = env_file();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let prefix = format!("{key}=");
    let mut found = false;
    for l in lines.iter_mut() {
        if l_trim(l).starts_with(&prefix) {
            *l = format!("{key}={value}");
            found = true;
            break;
        }
    }
    if !found {
        lines.push(format!("{key}={value}"));
    }
    let tmp = format!("{}.tmp", path.display());
    std::fs::write(&tmp, lines.join("\n") + "\n")?;
    std::fs::rename(&tmp, &path)
}

fn l_trim(l: &str) -> String {
    l.trim_start().to_string()
}

fn sha1_hex(data: &[u8]) -> String {
    let d = Sha1::digest(data);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_eq(a: &str, b: &str) -> bool {
    // length-constant compare (values here are digests, not secrets per se,
    // but keep the habit)
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        d |= x ^ y;
    }
    d == 0
}

pub fn verify_password(salt: &str, digest: &str, password: &str) -> bool {
    hex_eq(digest, &sha1_hex(format!("{salt}{password}").as_bytes()))
}

// ── TOTP (RFC 6238, SHA1, 6 digits, 30s step, ±1 window) ────────────────────

const B32: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

pub fn base32_encode(data: &[u8]) -> String {
    let mut out = String::new();
    let mut buf = 0u32;
    let mut bits = 0;
    for &b in data {
        buf = (buf << 8) | b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(B32[((buf >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(B32[((buf << (5 - bits)) & 31) as usize] as char);
    }
    out
}

pub fn base32_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0;
    for c in s.chars() {
        if c == '=' || c.is_whitespace() {
            continue;
        }
        let up = c.to_ascii_uppercase() as u8;
        let idx = B32.iter().position(|&b| b == up)?;
        buf = (buf << 5) | idx as u32;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

fn hmac_sha1(key: &[u8], msg: &[u8]) -> [u8; 20] {
    let mut k = key.to_vec();
    if k.len() > 64 {
        k = Sha1::digest(&k).to_vec();
    }
    k.resize(64, 0);
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    let mut inner = Sha1::new();
    inner.update(&ipad);
    inner.update(msg);
    let ih = inner.finalize();
    let mut outer = Sha1::new();
    outer.update(&opad);
    outer.update(ih);
    outer.finalize().into()
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn totp_at(secret: &str, counter: u64) -> Option<u32> {
    let key = base32_decode(secret)?;
    if key.is_empty() {
        return None;
    }
    let mac = hmac_sha1(&key, &counter.to_be_bytes());
    let off = (mac[19] & 0x0f) as usize;
    let code = ((mac[off] as u32 & 0x7f) << 24)
        | ((mac[off + 1] as u32) << 16)
        | ((mac[off + 2] as u32) << 8)
        | mac[off + 3] as u32;
    Some(code % 1_000_000)
}

/// Accept a code within ±1 step (90s window), like authenticator apps do.
pub fn totp_verify(secret: &str, code: &str) -> bool {
    let Ok(code) = code.trim().parse::<u32>() else { return false };
    let step = now_secs() / 30;
    for d in [0u64, 1, u64::MAX] {
        let c = if d == u64::MAX { step.wrapping_sub(1) } else { step + d };
        if totp_at(secret, c) == Some(code) {
            return true;
        }
    }
    false
}

pub fn random_bytes(n: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; n];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf))
        .ok()?;
    Some(buf)
}

pub fn random_hex(bytes: usize) -> Option<String> {
    Some(random_bytes(bytes)?.iter().map(|b| format!("{b:02x}")).collect())
}

// ── sessions ────────────────────────────────────────────────────────────────

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Session {
    pub user: String,
    pub admin: bool,
    pub expires: u64, // unix secs
    /// true for API-key sessions (model-only surface, never admin)
    #[serde(default)]
    pub api: bool,
}

/// Per-user TOTP secrets (optional 2FA for non-admin accounts), file-backed
/// like the session/invite stores: ~/.config/sophia/user-totp.json (0600,
/// override with SOPHIA_USER_TOTP_FILE).
/// Owner-defined switch identities: which accounts a signed-in session may
/// swap into without re-authenticating (the owner's admin/member pair, test
/// aliases). Private file config, same store shape as the TOTP store:
/// ~/.config/sophia/account-links.json (override: SOPHIA_ACCOUNT_LINKS_FILE).
/// A linked account that does not exist yet is created on first switch; its
/// admin-ness then follows ADMINS, never the switch itself.
pub fn links_path() -> PathBuf {
    std::env::var("SOPHIA_ACCOUNT_LINKS_FILE").map(PathBuf::from).unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(home).join(".config").join("sophia").join("account-links.json")
    })
}

/// The identities `user` may switch to, in file order. Entries are either a
/// plain array or an object {targets: [...], label: "..."} — the label is the
/// human-readable name shown in the account menu.
pub fn linked_users(user: &str) -> Vec<String> {
    let Some(entry) = link_entry(user) else { return Vec::new() };
    let arr = entry.as_array().or_else(|| entry.get("targets").and_then(|t| t.as_array()));
    arr.map(|a| a.iter().filter_map(|s| s.as_str()).map(str::to_string).collect()).unwrap_or_default()
}

/// Human-readable label for an identity, if the links file carries one.
pub fn user_label(user: &str) -> Option<String> {
    let entry = link_entry(user)?;
    entry.get("label").and_then(|l| l.as_str()).map(str::to_string)
}

fn link_entry(user: &str) -> Option<serde_json::Value> {
    let Ok(text) = std::fs::read_to_string(links_path()) else { return None };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return None };
    v.get(user).cloned()
}

/// Per-user TOTP secrets (optional 2FA for non-admin accounts), file-backed
/// like the session/invite stores: ~/.config/sophia/user-totp.json (0600,
/// override with SOPHIA_USER_TOTP_FILE).
#[derive(Default)]
struct UserTotpStore {
    inner: Mutex<HashMap<String, String>>, // user -> base32 secret
    path: PathBuf,
}

impl UserTotpStore {
    fn new() -> Self {
        let path = std::env::var("SOPHIA_USER_TOTP_FILE").map(PathBuf::from).unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
            PathBuf::from(home).join(".config").join("sophia").join("user-totp.json")
        });
        let store = UserTotpStore { inner: Mutex::new(HashMap::new()), path };
        if let Ok(text) = std::fs::read_to_string(&store.path) {
            if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&text) {
                *store.inner.lock().expect("user totp lock") = map;
            }
        }
        store
    }

    fn get(&self, user: &str) -> Option<String> {
        self.inner.lock().expect("user totp lock").get(user).cloned()
    }

    fn set(&self, user: &str, secret: &str) {
        self.inner.lock().expect("user totp lock").insert(user.to_string(), secret.to_string());
        self.save();
    }

    fn remove(&self, user: &str) -> bool {
        let had = self.inner.lock().expect("user totp lock").remove(user).is_some();
        if had {
            self.save();
        }
        had
    }

    fn save(&self) {
        let map = self.inner.lock().expect("user totp lock");
        let Ok(text) = serde_json::to_string_pretty(&*map) else { return };
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let tmp = format!("{}.tmp", self.path.display());
        if std::fs::write(&tmp, text).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
            }
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }
}

pub struct Auth {
    sessions: Mutex<HashMap<String, Session>>,
    /// secret staged by /v1/admin/totp/enroll, saved on confirm
    pending_totp: Mutex<Option<String>>,
    /// user -> unix ts of the last passed login test (the /live console's
    /// pre-flight for enabling/disabling live mode)
    login_tests: Mutex<HashMap<String, u64>>,
    /// per-user optional 2FA (non-admin self-enrollment)
    user_totp: UserTotpStore,
    /// user -> secret staged by /v1/auth/2fa/enroll, saved on confirm
    pending_user_totp: Mutex<HashMap<String, String>>,
}

const LOGIN_TEST_TTL: u64 = 15 * 60;

impl Default for Auth {
    fn default() -> Self {
        Auth {
            sessions: Mutex::new(HashMap::new()),
            pending_totp: Mutex::new(None),
            login_tests: Mutex::new(HashMap::new()),
            user_totp: UserTotpStore::new(),
            pending_user_totp: Mutex::new(HashMap::new()),
        }
    }
}

impl Auth {
    // ── per-user optional 2FA ──────────────────────────────────────────────

    /// The user's own enrolled secret, if any.
    pub fn user_totp_secret(&self, user: &str) -> Option<String> {
        self.user_totp.get(user)
    }

    pub fn has_user_totp(&self, user: &str) -> bool {
        self.user_totp.get(user).is_some()
    }

    /// Stage a fresh secret for `user` and return it (with the otpauth URI
    /// built by the caller). Confirmation persists it.
    pub fn stage_user_totp(&self, user: &str) -> Option<String> {
        let bytes = random_bytes(20)?;
        let secret = base32_encode(&bytes);
        self.pending_user_totp.lock().expect("pending user totp").insert(user.to_string(), secret.clone());
        Some(secret)
    }

    /// Verify a code against the staged secret; on success persist it.
    pub fn confirm_user_totp(&self, user: &str, code: &str) -> bool {
        let pending = self.pending_user_totp.lock().expect("pending user totp").get(user).cloned();
        let Some(secret) = pending else { return false };
        if !totp_verify(&secret, code) {
            return false;
        }
        self.user_totp.set(user, &secret);
        self.pending_user_totp.lock().expect("pending user totp").remove(user);
        true
    }

    /// Drop a user's 2FA (self-disable with code, or admin reset).
    pub fn remove_user_totp(&self, user: &str) -> bool {
        self.pending_user_totp.lock().expect("pending user totp").remove(user);
        self.user_totp.remove(user)
    }
    pub fn login(&self, user: &str, password: &str) -> Option<(String, Session)> {
        let env = current_env();
        let (salt, digest) = env
            .accounts
            .iter()
            .find(|(u, _, _)| u == user)
            .map(|(_, s, d)| (s.clone(), d.clone()))?;
        if !verify_password(&salt, &digest, password) {
            return None;
        }
        let admin = env.admins.iter().any(|a| a == user);
        self.issue(user, admin)
    }

    /// Issue a session for an account whose identity was already proven by an
    /// external authority: the wallet embed handoff spends a one-time
    /// wallet-platform token against the authorize endpoint before calling this.
    /// No password and no 2FA are checked — the wallet session *is* the
    /// credential. The account must already exist (the handoff creates it on
    /// first use with a random password nobody types).
    pub fn issue_for(&self, user: &str) -> Option<(String, Session)> {
        let env = current_env();
        if !env.accounts.iter().any(|(u, _, _)| u == user) {
            return None;
        }
        let admin = env.admins.iter().any(|a| a == user);
        self.issue(user, admin)
    }

    fn issue(&self, user: &str, admin: bool) -> Option<(String, Session)> {
        let token = random_hex(24)?;
        let sess = Session {
            user: user.to_string(),
            admin,
            expires: now_secs() + TTL_SECS,
            api: false,
        };
        self.sessions.lock().expect("sessions lock").insert(token.clone(), sess.clone());
        self.save_sessions();
        Some((token, sess))
    }

    /// Validate a token. Expiry is fixed at issue time (sliding would force
    /// a disk write per request); sessions survive harness restarts.
    pub fn verify(&self, token: &str) -> Option<Session> {
        if token.is_empty() {
            return None;
        }
        let now = now_secs();
        let mut map = self.sessions.lock().expect("sessions lock");
        let sess = map.get(token)?.clone();
        if sess.expires < now {
            map.remove(token);
            drop(map);
            self.save_sessions();
            return None;
        }
        Some(sess)
    }

    pub fn revoke(&self, token: &str) {
        self.sessions.lock().expect("sessions lock").remove(token);
        self.save_sessions();
    }

    /// Sessions live on disk (~/.config/sophia/harness-sessions.json, 0600,
    /// override with SOPHIA_SESSIONS_FILE) so a harness restart doesn't log
    /// everybody out. The file holds bearer tokens — treat it like .env.
    pub fn sessions_path() -> PathBuf {
        if let Ok(p) = std::env::var("SOPHIA_SESSIONS_FILE") {
            return PathBuf::from(p);
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(home).join(".config").join("sophia").join("harness-sessions.json")
    }

    pub fn load_sessions(&self) {
        let Ok(text) = std::fs::read_to_string(Self::sessions_path()) else { return };
        let Ok(map) = serde_json::from_str::<HashMap<String, Session>>(&text) else { return };
        let now = now_secs();
        let mut store = self.sessions.lock().expect("sessions lock");
        for (tok, sess) in map {
            if sess.expires >= now {
                store.insert(tok, sess);
            }
        }
    }

    fn save_sessions(&self) {
        let path = Self::sessions_path();
        let Some(dir) = path.parent() else { return };
        let _ = std::fs::create_dir_all(dir);
        let map = self.sessions.lock().expect("sessions lock");
        let Ok(text) = serde_json::to_string(&*map) else { return };
        let tmp = format!("{}.tmp", path.display());
        if std::fs::write(&tmp, text).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
            }
            let _ = std::fs::rename(&tmp, &path);
        }
    }

    pub fn pending_totp(&self) -> Option<String> {
        self.pending_totp.lock().expect("pending lock").clone()
    }

    pub fn set_pending_totp(&self, v: Option<String>) {
        *self.pending_totp.lock().expect("pending lock") = v;
    }

    /// Verify credentials without issuing a session (the /live console's
    /// login test). TOTP is checked by the caller (it owns the code field).
    pub fn check(&self, user: &str, password: &str) -> bool {
        let env = current_env();
        let Some((_, salt, digest)) = env.accounts.iter().find(|(u, _, _)| u == user) else {
            return false;
        };
        verify_password(salt, digest, password)
    }

    pub fn mark_login_test(&self, user: &str) {
        self.login_tests.lock().expect("tests lock").insert(user.to_string(), now_secs());
    }

    pub fn login_test_ok(&self, user: &str) -> bool {
        self.login_tests
            .lock()
            .expect("tests lock")
            .get(user)
            .map(|ts| now_secs() <= ts.saturating_add(LOGIN_TEST_TTL))
            .unwrap_or(false)
    }
}

/// Session token from a header map (X-Sophia-Token) — Authorization stays
/// reserved for the upstream OpenAI API key.
pub fn token_from_headers(headers: &hyper::header::HeaderMap) -> Option<String> {
    headers
        .get("x-sophia-token")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}

/// Session token from a URI query (?token=… — used by the WS terminal).
pub fn token_from_query(uri: &hyper::Uri) -> Option<String> {
    uri.query()?.split('&').find_map(|pair| pair.strip_prefix("token=").map(str::to_string)).filter(|s| !s.is_empty())
}

// ── external access: configured public origins + rotatable access key ───────

/// True for the domains listed in SOPHIA_PUBLIC_DOMAINS (comma-separated,
/// e.g. "example.com,app.example.com") — an entry matches the domain itself
/// and any of its subdomains at any depth. Strictly `host` or a `.{domain}`
/// suffix: `example.com.evil.co` and `notexample.com` do not pass. Unset
/// (the default) means no public domains: non-loopback callers need the
/// access key.
pub fn host_under_public_domains(host: &str) -> bool {
    let list = std::env::var("SOPHIA_PUBLIC_DOMAINS").unwrap_or_default();
    let h = host.to_ascii_lowercase();
    list.split(',')
        .filter_map(|d| {
            let d = d.trim().trim_start_matches('.').to_ascii_lowercase();
            if d.is_empty() { None } else { Some(d) }
        })
        .any(|d| h == d || h.ends_with(&format!(".{d}")))
}

/// Host part of an Origin/Referer URL value ("https://host[:port]/path").
fn url_host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let hostport = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = hostport.rsplit('@').next().unwrap_or(""); // strip userinfo
    if let Some(rest) = hostport.strip_prefix('[') {
        // [::1]:port → ::1 (brackets dropped)
        rest.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    }
}

/// An Origin/Referer value whose host is one of the configured public
/// domains (SOPHIA_PUBLIC_DOMAINS)?
pub fn origin_url_ok(url: &str) -> bool {
    host_under_public_domains(url_host(url))
}

/// May `parent` frame Sophia for the wallet embed? The handoff token
/// alone is not enough: the origin that opened the frame must be a wallet
/// surface we own (SOPHIA_EMBED_ORIGINS, comma-separated exact origins).
/// Loopback dev origins (any port) always pass.
pub fn embed_parent_ok(parent: &str) -> bool {
    let p = parent.trim().trim_end_matches('/').to_ascii_lowercase();
    if parent.trim().is_empty() {
        return false;
    }
    for host in ["http://localhost", "http://127.0.0.1"] {
        if p == host {
            return true;
        }
        if let Some(rest) = p.strip_prefix(&format!("{host}:")) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    let mut allowed: Vec<String> = Vec::new();
    if let Ok(list) = std::env::var("SOPHIA_EMBED_ORIGINS") {
        for item in list.split(',') {
            let o = item.trim().trim_end_matches('/').to_ascii_lowercase();
            if !o.is_empty() && !allowed.contains(&o) {
                allowed.push(o);
            }
        }
    }
    allowed.iter().any(|a| *a == p)
}

/// A stable Sophia account name for a federated wallet member. The external
/// id is the wallet uuid — 36 chars with hyphens, 32 hex without — which
/// fits the account-name rule exactly. Anything unexpected is hashed
/// deterministically so the mapping stays stable and within bounds.
pub fn wallet_username(external_id: &str) -> Option<String> {
    let compact: String = external_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if !compact.is_empty() && compact.len() <= 32 {
        return Some(compact.to_ascii_lowercase());
    }
    let mut hasher = Sha1::new();
    hasher.update(external_id.as_bytes());
    let hex = sha1_hex(hasher.finalize().as_slice());
    Some(format!("w{}", &hex[..31]))
}

/// Non-loopback requests must come from a configured public-domain page
/// (SOPHIA_PUBLIC_DOMAINS): the Origin header (browsers send it on
/// cross-origin fetches and WS handshakes) or, failing that, the Referer.
/// Neither → false (the caller must present the access key instead).
pub fn origin_allowed(headers: &hyper::header::HeaderMap) -> bool {
    let header = headers
        .get(hyper::header::ORIGIN)
        .or_else(|| headers.get(hyper::header::REFERER));
    header.and_then(|v| v.to_str().ok()).map(origin_url_ok).unwrap_or(false)
}

/// CORS echo policy: loopback dev origins, same-network (private-range)
/// origins, and configured public-domain pages (SOPHIA_PUBLIC_DOMAINS) get
/// their Origin echoed back; anything else gets no ACAO header at all, so a
/// random website cannot read responses.
pub fn cors_origin_allowed(origin: &str) -> bool {
    let host = url_host(origin);
    let host = host.to_ascii_lowercase();
    if matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    if host_under_public_domains(&host) {
        return true;
    }
    // Pages served from a private network address are the owner's own
    // machines — a LAN server answers them.
    host.parse::<std::net::IpAddr>().map(crate::private_ip).unwrap_or(false)
}

/// Constant-time comparison for the access key (both sides are secrets).
fn secret_eq(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        d |= x ^ y;
    }
    d == 0
}

/// Does the presented value match the configured SOPHIA_ACCESS_KEY? An empty
/// configured key disables machine access entirely (nothing ever matches).
pub fn access_key_matches(expected: &str, presented: Option<String>) -> bool {
    !expected.is_empty() && presented.map(|p| secret_eq(expected, &p)).unwrap_or(false)
}

/// Access key from the X-Sophia-Access-Key header or the ?access_key= query
/// parameter, checked against SOPHIA_ACCESS_KEY (re-read every call, so
/// rotating the key in .env takes effect on the very next request).
pub fn access_key_ok(headers: &hyper::header::HeaderMap, uri: &hyper::Uri) -> bool {
    let expected = current_env().access_key;
    let presented = headers
        .get("x-sophia-access-key")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| {
            uri.query()?.split('&').find_map(|pair| {
                let (k, v) = pair.split_once('=')?;
                (k == "access_key").then(|| v.to_string())
            })
        });
    access_key_matches(&expected, presented)
}
// ── /live setup console support ──────────────────────────────────────────────

/// Salt + digest for a new account (digest = sha1(salt + password)),
/// mirroring tools/acc.py so both writers stay interchangeable.
pub fn new_account(_user: &str, password: &str) -> Option<(String, String)> {
    let salt = random_hex(8)?;
    let digest = sha1_hex(format!("{salt}{password}").as_bytes());
    Some((salt, digest))
}

pub fn render_accounts(accounts: &[(String, String, String)]) -> String {
    let mut v: Vec<&(String, String, String)> = accounts.iter().collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v.iter()
        .map(|(u, s, d)| format!("{u}:{s}:{d}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub(crate) fn docker_host_default() -> String {
    std::env::var("DOCKER_HOST").unwrap_or_else(|_| {
        let cwd = std::env::current_dir().unwrap_or_default();
        format!("unix://{}/drive/docker/runtime/production/docker.sock", cwd.display())
    })
}

fn run_cmd(program: &str, args: &[&str], input: Option<&str>, timeout_secs: u64) -> Option<String> {
    use std::process::{Command, Stdio};
    let mut child = Command::new(program)
        .args(args)
        .env("DOCKER_HOST", docker_host_default())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(data) = input {
        use std::io::Write;
        child.stdin.as_mut()?.write_all(data.as_bytes()).ok()?;
    }
    drop(child.stdin.take()); // EOF for the child
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(child.wait_with_output());
    });
    match rx.recv_timeout(std::time::Duration::from_secs(timeout_secs)) {
        Ok(Ok(out)) if out.status.success() => Some(String::from_utf8_lossy(&out.stdout).into_owned()),
        _ => None,
    }
}

/// Parse DATABASE_URL (postgresql://role:pw@host:port/db) — enough for the
/// docker-exec probe/mirror; no PG client needed on this host.
fn db_parts(url: &str) -> Option<(String, String, String)> {
    // (role, password, database)
    let rest = url.strip_prefix("postgresql://")?;
    let (auth, hostpart) = rest.split_once('@')?;
    let (role, pw) = match auth.split_once(':') {
        Some((r, p)) => (r.to_string(), p.to_string()),
        None => (auth.to_string(), String::new()),
    };
    let db = hostpart.split('/').nth(1).unwrap_or("sophia_drives").to_string();
    Some((role, pw, db))
}

fn db_container_ip() -> Option<String> {
    let cli = std::env::var("DOCKER_CLI").unwrap_or_else(|_| "drive/docker/bin/docker".into());
    let ct = std::env::var("SOPHIA_DB_CONTAINER").unwrap_or_else(|_| "yugabyte-db".into());
    let out = run_cmd(
        &cli,
        &["inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", &ct],
        None,
        3,
    )?;
    let ip = out.trim().to_string();
    if ip.is_empty() {
        None
    } else {
        Some(ip)
    }
}

/// Best-effort SQL against the production user-drives database (sophia_app
/// role, RLS-scoped to `user`). Never panics; returns false on any trouble.
pub fn db_sql(user: &str, sql: &str) -> bool {
    let env = current_env();
    let Some((role, pw, db)) = db_parts(&env.database_url) else { return false };
    let Some(ip) = db_container_ip() else { return false };
    let cli = std::env::var("DOCKER_CLI").unwrap_or_else(|_| "drive/docker/bin/docker".into());
    let ct = std::env::var("SOPHIA_DB_CONTAINER").unwrap_or_else(|_| "yugabyte-db".into());
    let full = format!("set sophia.username = '{user}';\n{sql}");
    let pwarg = format!("PGPASSWORD={pw}");
    let args: Vec<&str> = vec![
        "exec", "-i", "-e", &pwarg, &ct,
        "ysqlsh", "-h", &ip, "-U", &role, "-d", &db, "-v", "ON_ERROR_STOP=1",
    ];
    run_cmd(&cli, &args, Some(&full), 10).is_some()
}

/// Mirror an account into the database (best-effort; .env stays the source
/// of truth for login).
pub fn db_mirror_account(user: &str, salt: &str, digest: &str, is_admin: bool, delete: bool) {
    let sql = if delete {
        format!("delete from users where id = '{user}';")
    } else {
        format!(
            "insert into users (id, salt, password_hash, is_admin) values ('{user}', '{salt}', '{digest}', {admin})\n\
             on conflict (id) do update set salt = excluded.salt, password_hash = excluded.password_hash, is_admin = excluded.is_admin;",
            admin = if is_admin { "true" } else { "false" }
        )
    };
    db_sql(user, &sql);
}

/// Reachability probe for the /live status board.
pub fn db_reachable() -> Option<bool> {
    if current_env().database_url.is_empty() {
        return Some(false); // not configured
    }
    Some(db_sql("", "select 1;"))
}

/// Create an account (salt + digest auto-generated) and persist it to .env.
/// Mirrors into the production database best-effort. Used by the /live
/// first-run owner setup and the admin "add user" action.
pub fn create_account(user: &str, password: &str, make_admin: bool) -> Result<(), String> {
    if user.is_empty() || user.len() > 32
        || !user.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err("username: letters/digits/-/_ only, max 32 chars".into());
    }
    if password.chars().count() < 8 {
        return Err("password must be at least 8 characters".into());
    }
    let env = current_env();
    if env.accounts.iter().any(|(u, _, _)| u == user) {
        return Err(format!("account '{user}' already exists"));
    }
    let (salt, digest) = new_account(user, password).ok_or_else(|| "no rng".to_string())?;
    let mut accounts = env.accounts.clone();
    accounts.push((user.to_string(), salt.clone(), digest.clone()));
    env_set("ACCOUNTS", &render_accounts(&accounts))
        .map_err(|e| format!("cannot write .env: {e}"))?;
    let mut admins = env.admins.clone();
    if make_admin && !env.admins.iter().any(|a| a == user) {
        admins.push(user.to_string());
        env_set("ADMINS", &admins.join(","))
            .map_err(|e| format!("cannot write .env: {e}"))?;
    }
    db_mirror_account(user, &salt, &digest, admins.iter().any(|a| a == user), false);
    Ok(())
}

/// Remove an account from .env (+ database mirror). Callers enforce the
/// self-removal / last-admin guards.
pub fn remove_account(user: &str) -> Result<(), String> {
    let env = current_env();
    if !env.accounts.iter().any(|(u, _, _)| u == user) {
        return Err(format!("no such account: {user}"));
    }
    let accounts: Vec<(String, String, String)> =
        env.accounts.iter().filter(|(u, _, _)| *u != user).cloned().collect();
    env_set("ACCOUNTS", &render_accounts(&accounts))
        .map_err(|e| format!("cannot write .env: {e}"))?;
    let admins: Vec<String> = env.admins.iter().filter(|a| *a != user).cloned().collect();
    env_set("ADMINS", &admins.join(","))
        .map_err(|e| format!("cannot write .env: {e}"))?;
    db_mirror_account(user, "", "", false, true);
    Ok(())
}

/// SQL as the container superuser (yugabyte) — used for ALTER ROLE and
/// database-level setup that the app role may not perform.
fn db_superuser_sql(sql: &str) -> bool {
    let env = current_env();
    let Some((_role, _pw, db)) = db_parts(&env.database_url) else { return false };
    let Some(ip) = db_container_ip() else { return false };
    let ct = std::env::var("SOPHIA_DB_CONTAINER").unwrap_or_else(|_| "yugabyte-db".into());
    let args: Vec<&str> = vec![
        "exec", "-i", &ct, "ysqlsh", "-h", &ip, "-U", "yugabyte",
        "-d", &db, "-v", "ON_ERROR_STOP=1", "-c", sql,
    ];
    run_cmd(&cli_default(), &args, None, 10).is_some()
}

fn cli_default() -> String {
    std::env::var("DOCKER_CLI").unwrap_or_else(|_| "drive/docker/bin/docker".into())
}

/// Set a role's password, verify the new password actually authenticates,
/// then persist it into .env (DATABASE_URL for `app`, SOPHIA_DB_OWNER_PASSWORD
/// for `owner`). Returns the password on success so the console can show it once.
pub fn db_set_password(role: &str, custom: Option<&str>) -> Result<String, String> {
    let (sql_role, env_key) = match role {
        "app" | "sophia_app" => ("sophia_app", "app"),
        "owner" | "sophia_owner" => ("sophia_owner", "owner"),
        _ => return Err("role must be 'app' or 'owner'".into()),
    };
    let password = match custom {
        Some(p) if !p.is_empty() => {
            if !p.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.') {
                return Err("custom password: letters/digits/-/_/. only".into());
            }
            if p.len() < 12 {
                return Err("custom password: at least 12 characters".into());
            }
            p.to_string()
        }
        _ => random_bytes(32).map(|b| b.iter().map(|x| format!("{x:02x}")).collect())
            .ok_or_else(|| "no rng".to_string())?,
    };
    let escaped = password.replace('\'', "''");
    // 1. change it
    if !db_superuser_sql(&format!("ALTER ROLE {sql_role} WITH PASSWORD '{escaped}';")) {
        return Err("could not run ALTER ROLE (is the database container up?)".into());
    }
    // 2. verify the new password authenticates before touching .env
    let verify = db_sql_with_password(sql_role, &password, "select 1;");
    if !verify {
        return Err("password changed but verification failed — .env NOT updated".into());
    }
    // 3. persist
    if env_key == "app" {
        let url = current_env().database_url;
        let Some(new_url) = set_url_password(&url, &password) else {
            return Err("password changed but DATABASE_URL could not be rewritten".into());
        };
        env_set("DATABASE_URL", &new_url).map_err(|e| format!("cannot write .env: {e}"))?;
    } else {
        env_set("SOPHIA_DB_OWNER_PASSWORD", &password)
            .map_err(|e| format!("cannot write .env: {e}"))?;
    }
    Ok(password)
}

/// Connect as `role` with `password` and run a trivial query.
fn db_sql_with_password(role: &str, password: &str, sql: &str) -> bool {
    let env = current_env();
    let Some((_r, _p, db)) = db_parts(&env.database_url) else { return false };
    let Some(ip) = db_container_ip() else { return false };
    let ct = std::env::var("SOPHIA_DB_CONTAINER").unwrap_or_else(|_| "yugabyte-db".into());
    let pwarg = format!("PGPASSWORD={password}");
    let args: Vec<&str> = vec![
        "exec", "-i", "-e", &pwarg, &ct,
        "ysqlsh", "-h", &ip, "-U", role, "-d", &db, "-v", "ON_ERROR_STOP=1", "-c", sql,
    ];
    run_cmd(&cli_default(), &args, None, 10).is_some()
}

/// Replace the password component of a postgresql:// URL (user:pass@host/…).
fn set_url_password(url: &str, password: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let (userinfo, hostpart) = rest.split_once('@')?;
    let user = userinfo.split_once(':').map(|(u, _)| u).unwrap_or(userinfo);
    Some(format!("{scheme}://{user}:{password}@{hostpart}"))
}
