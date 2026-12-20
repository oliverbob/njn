//! apikeys.rs — API keys for programmatic access to the harness.
//!
//! Master switch: `METERING=true` (.env). With it on, this installation
//! accepts callers from anywhere on the network that present a key —
//! `Authorization: Bearer sk-sophia-…` (the standard shape), `X-Sophia-Api-Key`,
//! or `?api_key=` — and every completion is metered against the key:
//! request count, prompt/completion/total tokens, last used, plus a
//! per-completion usage log. An optional lifetime token cap (`token_limit`)
//! cuts the key off with a 429 once the budget is spent.
//!
//! Keys live in their own database — ~/.config/sophia/api-keys.db (SQLite,
//! 0600, override with SOPHIA_API_KEYS_DB; one-time migration from the old
//! repo-local drive/api-keys.db) — machine-canonical so every harness
//! surface on the box shares one store. Only the SHA-256 of a key is stored;
//! the plaintext is shown once at creation and never again. Management:
//! POST/GET /v1/keys (admin) or tools/apikey.py.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::auth::random_hex;

const PREFIX: &str = "sk-sophia-";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS api_keys (
  id                TEXT PRIMARY KEY,
  user              TEXT NOT NULL,
  hash              TEXT NOT NULL UNIQUE,
  created           INTEGER NOT NULL,
  expires           INTEGER,
  revoked           INTEGER NOT NULL DEFAULT 0,
  token_limit       INTEGER,
  requests          INTEGER NOT NULL DEFAULT 0,
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  total_tokens      INTEGER NOT NULL DEFAULT 0,
  last_used         INTEGER
);
CREATE TABLE IF NOT EXISTS api_usage (
  seq              INTEGER PRIMARY KEY AUTOINCREMENT,
  key_id           TEXT NOT NULL,
  ts               INTEGER NOT NULL,
  prompt_tokens    INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  total_tokens     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS api_usage_key ON api_usage (key_id, seq);
";

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Column list shared by every SELECT over api_keys.
const COLS: &str =
    "id, user, created, expires, revoked, token_limit, requests, prompt_tokens, completion_tokens, total_tokens, last_used";

fn sha256_hex(data: &str) -> String {
    let d = Sha256::digest(data.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// What an authenticated API caller carries through a request.
#[derive(Clone)]
pub struct Ident {
    pub id: String,
    pub name: String,
}

/// A stored key, as exposed by the management endpoints (no hash).
pub struct KeyView {
    pub id: String,
    pub user: String,
    pub created: u64,
    pub expires: Option<u64>,
    pub revoked: bool,
    pub token_limit: Option<u64>,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub last_used: Option<u64>,
}

impl KeyView {
    pub fn json(&self) -> Value {
        json!({
            "id": self.id, "user": self.user, "created": self.created,
            "expires": self.expires, "revoked": self.revoked,
            "token_limit": self.token_limit, "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens, "last_used": self.last_used,
        })
    }
}

pub struct ApiKeyStore {
    conn: Mutex<Connection>,
}

impl ApiKeyStore {
    pub fn new() -> Self {
        // Machine-canonical location: every harness surface on this box
        // (whatever port, whatever cwd) shares one key database — the same
        // home as sessions and the upstream config. SOPHIA_API_KEYS_DB
        // overrides for special cases.
        let path = std::env::var("SOPHIA_API_KEYS_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
                PathBuf::from(home).join(".config").join("sophia").join("api-keys.db")
            });
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // One-time migration: keys issued before the move live in the repo's
        // drive/ dir (cwd-relative). Carry them over so nothing is orphaned.
        if !path.exists() {
            let legacy = PathBuf::from("drive/api-keys.db");
            if legacy.exists() && std::fs::rename(&legacy, &path).is_ok() {
                eprintln!("[apikeys] migrated key database {} -> {}", legacy.display(), path.display());
            }
        }
        let conn = Connection::open(&path)
            .unwrap_or_else(|e| panic!("cannot open api-keys database {}: {e}", path.display()));
        conn.execute_batch(SCHEMA).expect("api-keys schema");
        // older databases stored the subject under `name`
        let _ = conn.execute("ALTER TABLE api_keys RENAME COLUMN name TO user", []);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
        ApiKeyStore { conn: Mutex::new(conn) }
    }

    fn row_to_view(row: &rusqlite::Row) -> rusqlite::Result<KeyView> {
        Ok(KeyView {
            id: row.get("id")?,
            user: row.get("user")?,
            created: row.get("created")?,
            expires: row.get("expires")?,
            revoked: row.get::<_, i64>("revoked")? != 0,
            token_limit: row.get("token_limit")?,
            requests: row.get("requests")?,
            prompt_tokens: row.get("prompt_tokens")?,
            completion_tokens: row.get("completion_tokens")?,
            total_tokens: row.get("total_tokens")?,
            last_used: row.get("last_used")?,
        })
    }

    /// Mint a key for a user account. Returns the stored record and the
    /// plaintext (shown once).
    pub fn generate(&self, user: &str, token_limit: Option<u64>, expires_days: Option<u64>) -> Result<(KeyView, String), String> {
        let user = user.trim();
        if user.is_empty() || user.len() > 64 {
            return Err("user: 1-64 characters".into());
        }
        let plaintext = format!("{PREFIX}{}", random_hex(24).ok_or("no rng")?);
        let id = random_hex(4).ok_or("no rng")?;
        let hash = sha256_hex(&plaintext);
        let expires = expires_days_to_ts(expires_days);
        let conn = self.conn.lock().expect("api keys lock");
        conn.prepare("INSERT INTO api_keys (id, user, hash, created, expires, token_limit) VALUES (?1, ?2, ?3, ?4, ?5, ?6)")
            .and_then(|mut st| {
                st.execute(params![id, user, hash, now() as i64, expires.map(|e| e as i64), token_limit.map(|t| t as i64)])?;
                Ok(())
            })
            .map_err(|e| format!("cannot store key: {e}"))?;
        drop(conn);
        Ok((self.get(&id).expect("key just inserted"), plaintext))
    }

    /// Identify a caller from the request: `Authorization: Bearer sk-sophia-…`
    /// (a non-`sk-sophia-` bearer is someone else's key and passes through
    /// untouched), `X-Sophia-Api-Key`, or `?api_key=`.
    pub fn identify(&self, headers: &hyper::header::HeaderMap, uri: &hyper::Uri) -> Option<Ident> {
        let mut candidate: Option<String> = None;
        if let Some(v) = headers.get(hyper::header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
            if let Some(rest) = v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")) {
                let rest = rest.trim();
                if rest.starts_with(PREFIX) {
                    candidate = Some(rest.to_string());
                }
            }
        }
        if candidate.is_none() {
            if let Some(v) = headers.get("x-sophia-api-key").and_then(|v| v.to_str().ok()) {
                let v = v.trim();
                if v.starts_with(PREFIX) {
                    candidate = Some(v.to_string());
                }
            }
        }
        if candidate.is_none() {
            candidate = uri.query()?.split('&').find_map(|pair| {
                let (k, v) = pair.split_once('=')?;
                (k == "api_key" && v.starts_with(PREFIX)).then(|| v.to_string())
            });
        }
        let candidate = candidate?;
        let hash = sha256_hex(&candidate);
        let conn = self.conn.lock().expect("api keys lock");
        let row = conn
            .query_row(
                &format!("SELECT {COLS} FROM api_keys WHERE hash = ?1 AND revoked = 0 AND (expires IS NULL OR expires > ?2)"),
                params![hash, now() as i64],
                Self::row_to_view,
            )
            .ok()?;
        Some(Ident { id: row.id, name: row.user })
    }

    /// True once the key's lifetime token cap is spent.
    pub fn quota_exceeded(&self, id: &str) -> bool {
        let conn = self.conn.lock().expect("api keys lock");
        conn.query_row(
            "SELECT token_limit, total_tokens FROM api_keys WHERE id = ?1",
            params![id],
            |row| Ok((row.get::<_, Option<i64>>("token_limit")?, row.get::<_, i64>("total_tokens")?)),
        )
        .map(|(lim, total)| lim.map(|l| total >= l).unwrap_or(false))
        .unwrap_or(false)
    }

    /// Add one completion's metering to a key and its usage log.
    pub fn record_usage(&self, id: &str, prompt_tokens: u64, completion_tokens: u64) {
        let conn = self.conn.lock().expect("api keys lock");
        let total = prompt_tokens.saturating_add(completion_tokens) as i64;
        let _ = conn.execute(
            "UPDATE api_keys SET requests = requests + 1, prompt_tokens = prompt_tokens + ?2, \
             completion_tokens = completion_tokens + ?3, total_tokens = total_tokens + ?4, last_used = ?5 \
             WHERE id = ?1",
            params![id, prompt_tokens as i64, completion_tokens as i64, total, now() as i64],
        );
        let _ = conn.execute(
            "INSERT INTO api_usage (key_id, ts, prompt_tokens, completion_tokens, total_tokens) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![id, now() as i64, prompt_tokens as i64, completion_tokens as i64, total],
        );
    }

    /// Recent usage rows for one key (newest first).
    pub fn usage_history(&self, id: &str, limit: u64) -> Vec<Value> {
        let conn = self.conn.lock().expect("api keys lock");
        let mut stmt = match conn.prepare(
            "SELECT ts, prompt_tokens, completion_tokens, total_tokens FROM api_usage WHERE key_id = ?1 ORDER BY seq DESC LIMIT ?2",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        stmt.query_map(params![id, limit as i64], |row| {
            Ok(json!({
                "ts": row.get::<_, i64>(0)?,
                "prompt_tokens": row.get::<_, i64>(1)?,
                "completion_tokens": row.get::<_, i64>(2)?,
                "total_tokens": row.get::<_, i64>(3)?,
            }))
        })
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
    }

    pub fn revoke(&self, id: &str) -> bool {
        let conn = self.conn.lock().expect("api keys lock");
        conn.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?1 AND revoked = 0", params![id])
            .map(|n| n > 0)
            .unwrap_or(false)
    }

    /// Revoke every key belonging to a user (called when the account goes).
    pub fn revoke_user(&self, user: &str) -> usize {
        let conn = self.conn.lock().expect("api keys lock");
        conn.execute("UPDATE api_keys SET revoked = 1 WHERE user = ?1 AND revoked = 0", params![user])
            .unwrap_or(0)
    }

    /// Delete a user's keys and their usage rows entirely (remove-user).
    pub fn purge_user(&self, user: &str) -> usize {
        let conn = self.conn.lock().expect("api keys lock");
        let _ = conn.execute(
            "DELETE FROM api_usage WHERE key_id IN (SELECT id FROM api_keys WHERE user = ?1)",
            params![user],
        );
        conn.execute("DELETE FROM api_keys WHERE user = ?1", params![user]).unwrap_or(0)
    }

    /// (keys, active keys, total tokens, most recent last_used) for a user.
    pub fn stats(&self, user: &str) -> (u64, u64, u64, Option<u64>) {
        let conn = self.conn.lock().expect("api keys lock");
        conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN revoked = 0 THEN 1 ELSE 0 END), 0), COALESCE(SUM(total_tokens), 0), MAX(last_used) FROM api_keys WHERE user = ?1",
            params![user],
            |row| Ok((row.get::<_, u64>(0)?, row.get::<_, u64>(1)?, row.get::<_, u64>(2)?, row.get::<_, Option<u64>>(3)?)),
        )
        .unwrap_or((0, 0, 0, None))
    }

    /// Recent completions across a user's keys, newest first.
    pub fn recent_usage(&self, user: &str, limit: u64) -> Vec<Value> {
        let conn = self.conn.lock().expect("api keys lock");
        let mut stmt = match conn.prepare(
            "SELECT u.ts, u.prompt_tokens, u.completion_tokens, u.total_tokens, k.id \
             FROM api_usage u JOIN api_keys k ON k.id = u.key_id WHERE k.user = ?1 \
             ORDER BY u.seq DESC LIMIT ?2",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        stmt.query_map(params![user, limit as i64], |row| {
            Ok(json!({
                "ts": row.get::<_, i64>(0)?,
                "prompt_tokens": row.get::<_, i64>(1)?,
                "completion_tokens": row.get::<_, i64>(2)?,
                "total_tokens": row.get::<_, i64>(3)?,
                "key": row.get::<_, String>(4)?,
            }))
        })
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
    }

    pub fn list(&self) -> Vec<KeyView> {
        let conn = self.conn.lock().expect("api keys lock");
        let mut stmt = match conn.prepare(&format!("SELECT {COLS} FROM api_keys ORDER BY created")) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        stmt.query_map([], Self::row_to_view).map(|rows| rows.filter_map(Result::ok).collect()).unwrap_or_default()
    }

    pub fn get(&self, id: &str) -> Option<KeyView> {
        let conn = self.conn.lock().expect("api keys lock");
        conn.query_row(&format!("SELECT {COLS} FROM api_keys WHERE id = ?1"), params![id], Self::row_to_view).ok()
    }
}

fn expires_days_to_ts(days: Option<u64>) -> Option<u64> {
    days.map(|d| now().saturating_add(d.saturating_mul(86400)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mint_quota_revoke_roundtrip() {
        let dir = std::env::temp_dir().join(format!("sophia-apikeys-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("SOPHIA_API_KEYS_DB", dir.join("keys.db"));
        let store = ApiKeyStore::new();
        let (key, plaintext) = store.generate("tester", Some(100), None).unwrap();
        assert!(plaintext.starts_with(PREFIX));
        assert_eq!(store.get(&key.id).unwrap().token_limit, Some(100));
        assert!(!store.quota_exceeded(&key.id));
        store.record_usage(&key.id, 60, 30);
        assert!(!store.quota_exceeded(&key.id)); // 90 < 100
        store.record_usage(&key.id, 5, 10); // 105 >= 100
        assert!(store.quota_exceeded(&key.id));
        assert_eq!(store.usage_history(&key.id, 10).len(), 2);
        assert!(store.revoke(&key.id));
        assert!(!store.revoke(&key.id));
        std::env::remove_var("SOPHIA_API_KEYS_DB");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
