//! Per-user workspace storage: metering, credit billing beyond a free
//! headroom, a 7-day grace period and the periodic auto-wipe.
//!
//! Metering, debt tracking and the wipe policy are public product logic.
//! The actual credit spend is gated behind `local_extras` (production),
//! mirroring the generation tools: public builds meter and warn but never
//! charge. The wipe is additionally gated behind SOPHIA_STORAGE_WIPE=1 so
//! destructive behavior is opt-in per deployment.
//!
//! Ledger lives in the quota book (drive/image-quota.json) under "storage".

use serde_json::{json, Value};
use std::path::Path;

pub const HEADROOM_GB: f64 = 1.0;
pub const PRICE_PER_GB: f64 = 60.0; // credits per GB (= $1 at 60 credits/USDT)
pub const GRACE_DAYS: u64 = 7;
const DAY: u64 = 86_400;

pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn today() -> u64 {
    now() / DAY
}

/// Recursive size of a directory tree (symlinks skipped, errors ignored).
pub fn ws_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(p) = stack.pop() {
        let rd = match std::fs::read_dir(&p) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for ent in rd.flatten() {
            let ft = match ent.metadata() {
                Ok(m) => m.file_type(),
                Err(_) => continue,
            };
            if ft.is_dir() {
                stack.push(ent.path());
            } else if ft.is_file() {
                total += ent.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    total
}

struct Rec {
    billed_gb: f64,
    debt_since: Option<u64>,
    last_wipe: Option<u64>,
    samples: Vec<(u64, f64)>,
}

fn book() -> Value {
    std::fs::read_to_string(crate::agent::quota_path())
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or_else(|| json!({}))
}

fn read_rec(user: &str) -> (Value, Rec) {
    let mut v = book();
    if !v.is_object() {
        v = json!({});
    }
    if v.get("storage").and_then(|s| s.as_object()).is_none() {
        v["storage"] = json!({});
    }
    let e = &v["storage"][user];
    let rec = Rec {
        billed_gb: e.get("billed_gb").and_then(Value::as_f64).unwrap_or(0.0),
        debt_since: e.get("debt_since").and_then(Value::as_u64),
        last_wipe: e.get("last_wipe").and_then(Value::as_u64),
        samples: e
            .get("samples")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|p| {
                        Some((p.get(0)?.as_u64()?, p.get(1)?.as_f64()?))
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    (v, rec)
}

fn write_rec(v: &Value, user: &str, rec: &Rec) {
    let vv = v.clone();
    let tmp = crate::agent::quota_path().with_extension("tmp");
    let out = {
        let mut w = vv;
        let entry = json!({
            "billed_gb": rec.billed_gb,
            "debt_since": rec.debt_since,
            "last_wipe": rec.last_wipe,
            "samples": rec.samples,
        });
        w["storage"] = w["storage"].clone();
        if !w["storage"].is_object() {
            w["storage"] = json!({});
        }
        w["storage"][user] = entry;
        w
    };
    if let Ok(s) = serde_json::to_string(&out) {
        if std::fs::write(&tmp, s).is_ok() {
            let _ = std::fs::rename(&tmp, crate::agent::quota_path());
        }
    }
}

pub fn wipe_enabled() -> bool {
    std::env::var("SOPHIA_STORAGE_WIPE").as_deref().unwrap_or("0") == "1"
}

fn wipe_ws(ws: &Path) {
    let rd = match std::fs::read_dir(ws) {
        Ok(r) => r,
        Err(_) => return,
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let r = if ent.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        if r.is_err() {
            break;
        }
    }
}

pub enum Outcome {
    Free,
    Charged { gb: f64, cost: f64 },
    Debt { gb: f64 },
    Wiped,
}

/// Meter one workspace: charge/track debt beyond headroom, apply the 7-day
/// grace + wipe policy. Called at the start of each host agent turn.
pub fn evaluate(user: &str, ws: &Path) -> Outcome {
    let bytes = ws_bytes(ws);
    let (mut v, mut rec) = read_rec(user);
    let t = today();
    if rec.samples.last().map(|(d, _)| *d != t).unwrap_or(true) {
        rec.samples.push((t, bytes as f64));
        if rec.samples.len() > 30 {
            let n = rec.samples.len() - 30;
            rec.samples.drain(..n);
        }
    }
    let used_gb = bytes as f64 / 1e9;
    // 1) overdue debt wipes first, regardless of current size
    if let Some(debt) = rec.debt_since {
        let overdue = now().saturating_sub(debt) > GRACE_DAYS * DAY;
        if overdue && wipe_enabled() {
            wipe_ws(ws);
            rec.billed_gb = 0.0;
            rec.debt_since = None;
            rec.last_wipe = Some(now());
            write_rec(&v, user, &rec);
            return Outcome::Wiped;
        }
    }
    let mut outcome = Outcome::Free;
    if used_gb > HEADROOM_GB + 0.01 {
        let excess = used_gb - HEADROOM_GB - rec.billed_gb;
        if excess_over(excess) {
            let blocks = (excess.ceil()).max(1.0);
            let cost = blocks * PRICE_PER_GB;
            // The spend itself lives in the private (gitignored) extras layer;
            // tracked code only knows the neutral hook.
            #[cfg(local_extras)]
            {
                if crate::agent::extras_charge(user, cost) {
                    rec.billed_gb += blocks;
                    rec.debt_since = None;
                    write_rec(&v, user, &rec);
                    return Outcome::Charged { gb: blocks, cost };
                }
                rec.debt_since = rec.debt_since.or_else(|| Some(crate::storage::now()));
                write_rec(&v, user, &rec);
                return Outcome::Debt { gb: blocks };
            }
            #[cfg(not(local_extras))]
            {
                rec.billed_gb += blocks;
                write_rec(&v, user, &rec);
                return Outcome::Free;
            }
        }
    } else if let Some(debt) = rec.debt_since {
        // Back under headroom: debt resolves unless it is already overdue
        // (overdue debt only ever clears via a wipe, which runs above).
        let overdue = now().saturating_sub(debt) > GRACE_DAYS * DAY;
        if !overdue {
            rec.debt_since = None;
            write_rec(&v, user, &rec);
        }
    }
    Outcome::Free
}

fn excess_over(x: f64) -> bool {
    x > 0.05
}

/// Public view for /v1/storage.
pub fn status(user: &str, ws: Option<&Path>) -> Value {
    let (_v, rec) = read_rec(user);
    let bytes = ws.map(ws_bytes).unwrap_or(0);
    let used_gb = bytes as f64 / 1e9;
    let debt_days = rec.debt_since.map(|d| (now().saturating_sub(d) as f64) / DAY as f64);
    let wipe_due = rec
        .debt_since
        .map(|d| (GRACE_DAYS * DAY).saturating_sub(now().saturating_sub(d)) as f64 / DAY as f64);
    json!({
        "user": user,
        "used_bytes": bytes,
        "used_gb": used_gb,
        "headroom_gb": HEADROOM_GB,
        "billed_gb": rec.billed_gb,
        "debt_days": debt_days,
        "wipe_due_in_days": wipe_due,
        "last_wipe": rec.last_wipe,
        "samples": rec.samples,
    })
}

/// Admin view: every tracked user.
pub fn dump() -> Value {
    let v = book();
    let mut out = serde_json::Map::new();
    if let Some(obj) = v.get("storage").and_then(Value::as_object) {
        for (k, e) in obj {
            out.insert(
                k.clone(),
                json!({
                    "billed_gb": e.get("billed_gb"),
                    "debt_since": e.get("debt_since"),
                    "last_wipe": e.get("last_wipe"),
                    "samples": e.get("samples"),
                }),
            );
        }
    }
    json!({"headroom_gb": HEADROOM_GB, "price_per_gb_credits": PRICE_PER_GB, "grace_days": GRACE_DAYS, "wipe_enabled": wipe_enabled(), "users": out})
}