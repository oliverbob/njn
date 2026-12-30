// Draft: tracked license gate (neutral names; private key stays offline).
// Token format: base64url(payload_json) + "." + base64url(ed25519_sig)
// payload: {"product":"sophia","tier":"commercial","exp":<unix>,"licensee":"..."}
//
// Verification needs ed25519. Prefer the pure-rust crate (portable into
// containers); fall back to the openssl CLI if the crate is unavailable.
//
// KEY SOURCE (deployment): SOPHIA_LICENSE_KEY env, else ./license.json
// ({"key": "..."}), else ~/.config/njn/license.json. All gitignored/absent
// in a clean checkout -> licensed() == false -> blocked message.

use std::sync::OnceLock;

/// Message surfaced when a licensed feature is used without a license.
pub const BLOCKED_MSG: &str = "Buy the license to activate this feature.";

const PUBKEY_HEX: &str = "515ffc3267468f747d0d4ea37ae69edb851959f14110b445d94e60a4dfd3a71c";

pub fn licensed() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let token = std::env::var("SOPHIA_LICENSE_KEY").ok().filter(|s| !s.trim().is_empty())
            .or_else(|| read_file_key("./license.json"))
            .or_else(|| read_file_key(&format!("{}/.config/njn/license.json",
                std::env::var("HOME").unwrap_or_default())));
        let Some(token) = token else { return false };
        verify(&token)
    })
}

fn read_file_key(path: &str) -> Option<String> {
    let txt = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&txt).ok()?;
    v.get("key").and_then(|k| k.as_str()).map(str::to_string)
}

fn verify(token: &str) -> bool {
    verify_token(token)
}

/// Pure verification (testable): payload.signature, both base64url.
pub fn verify_token(token: &str) -> bool {
    verify_with(PUBKEY_HEX, token)
}

/// Verification against an explicit verifying key (tests use a throwaway key).
pub fn verify_with(pubhex: &str, token: &str) -> bool {
    let Some((pl, sg)) = token.split_once('.') else { return false };
    let Some(payload) = b64url_decode(pl) else { return false };
    let Some(sig) = b64url_decode(sg) else { return false };
    // expiry
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&payload) else { return false };
    let exp = v.get("exp").and_then(|e| e.as_u64()).unwrap_or(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs()).unwrap_or(0);
    if now >= exp { return false; }
    // signature (ed25519)
    ed25519_verify(pubhex, &payload, &sig)
}

fn b64url_decode(s: &str) -> Option<Vec<u8>> {
    let t = s.replace('-', "+").replace('_', "/");
    let pad = (4 - t.len() % 4) % 4;
    let t = format!("{t}{}", "=".repeat(pad));
    // hand-rolled base64url decode to avoid adding a codec dep
    fn dec(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62), b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::new();
    let b: Vec<u8> = t.into_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'=' { break; }
        let (h, l) = (dec(b[i]), dec(b[i + 1]));
        let (Some(h), Some(l)) = (h, l) else { break };
        out.push((h << 2) | (l >> 4));
        if i + 2 < b.len() && b[i + 2] != b'=' {
            let (l1, l2) = (dec(b[i + 1]), dec(b[i + 2]));
            let (Some(l1), Some(l2)) = (l1, l2) else { break };
            out.push(((l1 & 0xF) << 4) | (l2 >> 2));
            if i + 3 < b.len() && b[i + 3] != b'=' {
                let (l2, l3) = (dec(b[i + 2]), dec(b[i + 3]));
                let (Some(l2), Some(l3)) = (l2, l3) else { break };
                out.push(((l2 & 0x3) << 6) | l3);
            }
        }
        i += 4;
    }
    Some(out)
}

fn ed25519_verify(pubhex: &str, msg: &[u8], sig: &[u8]) -> bool {
    use ed25519_dalek::{Signature, VerifyingKey, Verifier};
    let Ok(pk_bytes) = hex_decode(pubhex) else { return false };
    let Ok(pk_arr): Result<[u8; 32], _> = pk_bytes.try_into() else { return false };
    let Ok(sig_arr): Result<[u8; 64], _> = sig.try_into() else { return false };
    let Ok(vk) = VerifyingKey::from_bytes(&pk_arr) else { return false };
    vk.verify(msg, &Signature::from_bytes(&sig_arr)).is_ok()
}

fn hex_decode(s: &str) -> Result<Vec<u8>, ()> {
    if s.len() % 2 != 0 { return Err(()); }
    (0..s.len()).step_by(2).map(|i| {
        u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| ())
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Throwaway ed25519 keypair generated for tests only; its public key is
    // NOT the production one, so these tokens can never activate anything.
    const TEST_PUB: &str = "3c5ac16770e991c945bd49b8a261fdc074e5d1ef20fd7d55f43ca90cf4ff763c";
    const TEST_TOKEN: &str = "eyJwcm9kdWN0Ijoic29waGlhIiwidGllciI6ImNvbW1lcmNpYWwiLCJleHAiOjQxMDI0NDQ4MDAsImxpY2Vuc2VlIjoidW5pdHRlc3QifQ.16cH6NYsr7FTW2tDidxgMsp1DtP_yc1HXNjv3q1m0_iH7eWVCa322uF2Uk3R-cZrIDrUFnRHlu3f5Jd53HBJCA";

    #[test]
    fn garbage_tokens_rejected() {
        assert!(!verify_token(""));
        assert!(!verify_token("no-dot"));
        assert!(!verify_token("a.b"));
        assert!(!verify_token("!!!!.!!!!"));
    }

    #[test]
    fn valid_token_accepted_with_matching_key() {
        assert!(verify_with(TEST_PUB, TEST_TOKEN));
    }

    #[test]
    fn valid_token_rejected_with_production_key() {
        // the throwaway test token must NOT verify against the real key
        assert!(!verify_with(PUBKEY_HEX, TEST_TOKEN));
    }

    #[test]
    fn tampered_token_rejected() {
        let (pl, sg) = TEST_TOKEN.split_once('.').unwrap();
        // flip one char of the signature
        let mut sg2 = sg.as_bytes().to_vec();
        sg2[10] = if sg2[10] == b'A' { b'B' } else { b'A' };
        let bad = format!("{}.{}", pl, String::from_utf8(sg2).unwrap());
        assert!(!verify_with(TEST_PUB, &bad));
    }
}