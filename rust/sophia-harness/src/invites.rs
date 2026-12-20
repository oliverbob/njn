//! invites.rs — single-use registration invites for /register.
//!
//! Admins mint invites from the /live console; anyone holding a code can
//! redeem it at /register to create a (non-admin) account. Codes are stored
//! in drive/invites.json (0600, override with SOPHIA_INVITES_FILE) and
//! consumed under a process-wide lock, so two simultaneous registrations
//! can't spend the same code.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Invite {
    pub code: String,
    pub created_by: String,
    pub created_at: u64,
    pub uses_left: u32,
    #[serde(default)]
    pub note: String,
}

// unambiguous alphabet: no I, O, 0, 1
const ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn gen_code(len: usize) -> Option<String> {
    let mut buf = vec![0u8; len];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut buf))
        .ok()?;
    Some(buf.iter().map(|b| ALPHABET[(*b as usize) % ALPHABET.len()] as char).collect())
}

pub struct InviteStore {
    inner: Mutex<BTreeMap<String, Invite>>,
    path: PathBuf,
}

impl InviteStore {
    pub fn new() -> Self {
        let path = std::env::var("SOPHIA_INVITES_FILE").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from("drive/invites.json")
        });
        let store = InviteStore { inner: Mutex::new(BTreeMap::new()), path };
        store.load();
        store
    }

    fn load(&self) {
        let Ok(text) = std::fs::read_to_string(&self.path) else { return };
        let Ok(map) = serde_json::from_str::<BTreeMap<String, Invite>>(&text) else { return };
        *self.inner.lock().expect("invites lock") = map;
    }

    fn save(&self) {
        let map = self.inner.lock().expect("invites lock");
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

    /// Mint a new invite. `uses` is clamped to 1..=50.
    pub fn create(&self, by: &str, uses: u32, note: &str) -> Option<Invite> {
        let mut map = self.inner.lock().expect("invites lock");
        let code = loop {
            let c = gen_code(10)?;
            if !map.contains_key(&c) {
                break c;
            }
        };
        let inv = Invite {
            code: code.clone(),
            created_by: by.to_string(),
            created_at: now(),
            uses_left: uses.clamp(1, 50),
            note: note.to_string(),
        };
        map.insert(code.clone(), inv.clone());
        drop(map);
        self.save();
        Some(inv)
    }

    pub fn list(&self) -> Vec<Invite> {
        let map = self.inner.lock().expect("invites lock");
        let mut v: Vec<Invite> = map.values().cloned().collect();
        v.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        v
    }

    pub fn revoke(&self, code: &str) -> bool {
        let mut map = self.inner.lock().expect("invites lock");
        let had = map.remove(code).is_some();
        drop(map);
        if had {
            self.save();
        }
        had
    }

    /// Check validity without consuming (registration peeks first, then
    /// creates the account, then consumes — with rollback on failure).
    pub fn peek(&self, code: &str) -> Result<(), String> {
        let map = self.inner.lock().expect("invites lock");
        match map.get(code) {
            None => Err("invalid invite code".into()),
            Some(inv) if inv.uses_left == 0 => Err("invite code exhausted".into()),
            Some(_) => Ok(()),
        }
    }

    /// Atomically check + decrement.
    pub fn consume(&self, code: &str) -> Result<(), String> {
        let mut map = self.inner.lock().expect("invites lock");
        match map.get(code) {
            None => Err("invalid invite code".into()),
            Some(inv) if inv.uses_left == 0 => Err("invite code exhausted".into()),
            Some(inv) => {
                let mut inv2 = inv.clone();
                inv2.uses_left -= 1;
                map.insert(code.to_string(), inv2);
                drop(map);
                self.save();
                Ok(())
            }
        }
    }
}