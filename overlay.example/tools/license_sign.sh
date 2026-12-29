#!/usr/bin/env bash
# Issue/verify Sophia commercial licenses (owner-side; private key never enters
# the repo). Usage:
#   ./license_sign.sh genkey          -> writes license_private.pem + prints pubkey hex for agent.rs
#   ./license_sign.sh sign <licensee> [days]  -> prints the token for license.json / SOPHIA_LICENSE_KEY
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
KEY="$DIR/../keys/license_private.pem"
case "${1:-}" in
  genkey)
    [ -f "$KEY" ] && { echo "key exists: $KEY"; exit 1; }
    openssl genpkey -algorithm ed25519 -out "$KEY"
    openssl pkey -in "$KEY" -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'; echo
    ;;
  sign)
    WHO="${2:?licensee}"; DAYS="${3:-365}"
    [ -f "$KEY" ] || { echo "no key; run genkey first"; exit 1; }
    EXP=$(( $(date +%s) + DAYS * 86400 ))
    PAYLOAD=$(printf '{"product":"sophia","tier":"commercial","exp":%s,"licensee":"%s"}' "$EXP" "$WHO")
    B64PL=$(printf '%s' "$PAYLOAD" | openssl base64 -A | tr '+/' '-_' | tr -d '=')
    SIG=$(TMP=$(mktemp); printf '%s' "$PAYLOAD" > "$TMP"; openssl pkeyutl -sign -inkey "$KEY" -in "$TMP" | openssl base64 -A | tr '+/' '-_' | tr -d '='; rm -f "$TMP")
    echo "${B64PL}.${SIG}"
    ;;
  verify)
    PUB_HEX="${PUBHEX:?set PUBHEX to the pubkey hex}"
    TOK="${2:?token}"
    PL=${TOK%%.*}; SG=${TOK#*.}
    printf '%s' "$PL" | tr '-_' '+/' | openssl base64 -d -A 2>/dev/null | head -c 200; echo
    ;;
esac