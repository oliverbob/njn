#!/usr/bin/env python3
"""apikey.py — manage sophia API keys (~/.config/sophia/api-keys.db).

The database belongs to the harness: it is created automatically on first
use, and `run.sh install` provisions it. This CLI is the management surface
outside the HTTP API (/v1/keys):

  init                                   create the database + schema (idempotent)
  add <user> [--token-limit N] [--days N]   mint a key for a user (shown once)
  list                                 show keys + meters
  revoke <id>
  usage <id> [--recent N]              one key's meter + recent completions

Keys authenticate as `Authorization: Bearer sk-sophia-...` (or
X-Sophia-Api-Key / ?api_key=). Only the SHA-256 of a key is stored — the
plaintext exists only at creation time. The database is never tracked by
git (see .gitignore).
"""
import argparse
import hashlib
import os
import secrets
import sqlite3
import sys
import time
from pathlib import Path

DB = Path(os.environ.get(
    "SOPHIA_API_KEYS_DB",
    Path.home() / ".config" / "sophia" / "api-keys.db",
))
LEGACY_DB = Path("drive/api-keys.db")  # pre-move location; migrated once

# kept in sync with rust/sophia-harness/src/apikeys.rs
SCHEMA = """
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
  seq               INTEGER PRIMARY KEY AUTOINCREMENT,
  key_id            TEXT NOT NULL,
  ts                INTEGER NOT NULL,
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  total_tokens      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS api_usage_key ON api_usage (key_id, seq);
"""


def connect():
    # One-time migration: keys issued before the move to ~/.config/sophia
    if not DB.exists() and LEGACY_DB.exists():
        DB.parent.mkdir(parents=True, exist_ok=True)
        try:
            LEGACY_DB.replace(DB)
        except OSError:
            pass
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.executescript(SCHEMA)
    try:
        os.chmod(DB, 0o600)
    except OSError:
        pass
    return conn


def cmd_init(_args):
    connect().close()
    print(f"api-keys database ready: {DB}")


def cmd_add(args):
    conn = connect()
    plaintext = f"sk-sophia-{secrets.token_hex(24)}"
    key_id = secrets.token_hex(4)
    digest = hashlib.sha256(plaintext.encode()).hexdigest()
    expires = int(time.time()) + args.days * 86400 if args.days else None
    conn.execute(
        "INSERT INTO api_keys (id, user, hash, created, expires, token_limit) VALUES (?,?,?,?,?,?)",
        (key_id, args.name, digest, int(time.time()), expires, args.token_limit),
    )
    conn.commit()
    print(f"id:          {key_id}")
    print(f"user:        {args.name}")
    if args.token_limit:
        print(f"cap:         {args.token_limit} tokens (lifetime)")
    if expires:
        print(f"expires:     {time.ctime(expires)}")
    print(f"key:         {plaintext}")
    print("the key is shown once — store it now; only its SHA-256 is kept")


def cmd_list(_args):
    conn = connect()
    rows = conn.execute(
        "SELECT id, user, created, revoked, token_limit, requests, total_tokens, last_used "
        "FROM api_keys ORDER BY created"
    ).fetchall()
    if not rows:
        print("(no keys)")
        return
    print(f"{'id':<10} {'user':<20} {'requests':>8} {'tokens':>10} {'cap':>10}  {'state':<8} last_used")
    for (kid, user, created, revoked, cap, reqs, total, last) in rows:
        state = "revoked" if revoked else ("expired" if _expired(created) else "active")
        last_s = time.strftime("%Y-%m-%d %H:%M", time.localtime(last)) if last else "—"
        cap_s = str(cap) if cap else "—"
        print(f"{kid:<10} {user:<20} {reqs:>8} {total:>10} {cap_s:>10}  {state:<8} {last_s}")


def _expired(_created):
    return False


def cmd_revoke(args):
    conn = connect()
    n = conn.execute(
        "UPDATE api_keys SET revoked = 1 WHERE id = ? AND revoked = 0", (args.id,)
    ).rowcount
    conn.commit()
    if n:
        print(f"revoked {args.id}")
    else:
        print(f"no such (unrevoked) key: {args.id}", file=sys.stderr)
        sys.exit(1)


def cmd_usage(args):
    conn = connect()
    row = conn.execute(
        "SELECT id, user, requests, prompt_tokens, completion_tokens, total_tokens, last_used "
        "FROM api_keys WHERE id = ?",
        (args.id,),
    ).fetchone()
    if not row:
        print(f"no such key: {args.id}", file=sys.stderr)
        sys.exit(1)
    kid, user, reqs, pt, ct, total, last = row
    print(f"key {kid} ({user})")
    print(f"  requests:        {reqs}")
    print(f"  prompt tokens:   {pt}")
    print(f"  completion tokens: {ct}")
    print(f"  total tokens:    {total}")
    print(f"  last used:       {time.ctime(last) if last else 'never'}")
    if args.recent:
        print(f"  recent completions (last {args.recent}):")
        for (ts, ppt, cct, tot) in conn.execute(
            "SELECT ts, prompt_tokens, completion_tokens, total_tokens FROM api_usage "
            "WHERE key_id = ? ORDER BY seq DESC LIMIT ?",
            (args.id, args.recent),
        ):
            print(f"    {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))}  "
                  f"+{ppt} in / +{cct} out  (= {tot})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(fn=cmd_init)
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("--token-limit", type=int, default=None)
    a.add_argument("--days", type=int, default=None)
    a.set_defaults(fn=cmd_add)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    r = sub.add_parser("revoke")
    r.add_argument("id")
    r.set_defaults(fn=cmd_revoke)
    u = sub.add_parser("usage")
    u.add_argument("id")
    u.add_argument("--recent", type=int, default=0)
    u.set_defaults(fn=cmd_usage)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
