#!/usr/bin/env python3
"""acc.py — manage sophia harness login accounts.

Accounts live in .env as  user:salt:sha1hex  entries (comma-separated in
ACCOUNTS). The digest is sha1(salt_hex_ascii + password_utf8) — the same
construction sophia-harness verifies at login. Admins (Local drive +
Settings/2FA) are listed in ADMINS; promote explicitly with --admin.

When DATABASE_URL is set in .env, accounts are mirrored into the production
user-drives database (users table) on a best-effort basis — the .env stays
the login source of truth; the database is the durable record.

  python3 tools/acc.py add [--admin] <user>   create/replace (asks twice)
  python3 tools/acc.py rm <user>              delete
  python3 tools/acc.py list                   show accounts + admins
"""
import getpass
import hashlib
import os
import secrets
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parent.parent
ENV = Path(os.environ.get("SOPHIA_ENV_FILE", str(REPO / ".env")))
EXAMPLE = REPO / ".env.example"
DOCKER_CLI = os.environ.get("DOCKER_CLI", str(REPO / "drive/docker/bin/docker"))
DOCKER_HOST = os.environ.get("DOCKER_HOST",
                           f"unix://{REPO}/drive/docker/runtime/production/docker.sock")
DB_CONTAINER = os.environ.get("SOPHIA_DB_CONTAINER", "yugabyte-db")


def read_env():
    out = {}
    if ENV.is_file():
        for line in ENV.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def write_env(env, path=ENV):
    # Rewrite the file, preserving comment lines and order of known keys.
    lines = []
    if path.is_file():
        lines = path.read_text().splitlines()
    seen = set()
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.startswith("#") else None
        if key in env:
            out.append(f"{key}={env[key]}")
            seen.add(key)
        else:
            out.append(line)
    for k, v in env.items():
        if k not in seen:
            out.append(f"{k}={v}")
    path.write_text("\n".join(out) + "\n")


def parse_accounts(raw):
    accs = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 3:
            continue
        accs[fields[0]] = (fields[1], fields[2])
    return accs


def render_accounts(accs):
    return ",".join(f"{u}:{s}:{h}" for u, (s, h) in sorted(accs.items()))


def db_sync(user, salt="", digest="", is_admin=False, delete=False):
    """Best-effort mirror into the production drives database. Returns
    True/False/None (None = no DATABASE_URL configured)."""
    env = read_env()
    url = env.get("DATABASE_URL", "")
    if not url:
        return None
    try:
        u = urlparse(url)
        role = u.username or "sophia_app"
        pw = u.password or ""
        db = (u.path or "/sophia_drives").lstrip("/") or "sophia_drives"
        ip = subprocess.run(
            [DOCKER_CLI, "inspect", "-f",
             "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", DB_CONTAINER],
            capture_output=True, text=True, timeout=10,
            env=dict(os.environ, DOCKER_HOST=DOCKER_HOST)).stdout.strip()
        if not ip:
            print(f"  (db: container {DB_CONTAINER} not running — skipped)")
            return False
        if delete:
            sql = (f"set sophia.username = '{user}';\n"
                   f"delete from users where id = '{user}';\n")
        else:
            sql = (f"set sophia.username = '{user}';\n"
                   f"insert into users (id, salt, password_hash, is_admin) values "
                   f"('{user}', '{salt}', '{digest}', {'true' if is_admin else 'false'})\n"
                   f"on conflict (id) do update set salt = excluded.salt, "
                   f"password_hash = excluded.password_hash, is_admin = excluded.is_admin;\n")
        r = subprocess.run(
            [DOCKER_CLI, "exec", "-i", "-e", f"PGPASSWORD={u.password or ''}",
             DB_CONTAINER, "ysqlsh", "-h", ip, "-U", role,
             "-d", (u.path or "/sophia_drives").lstrip("/") or "sophia_drives",
             "-v", "ON_ERROR_STOP=1"],
            input=sql.encode(), capture_output=True, timeout=15,
            env=dict(os.environ, DOCKER_HOST=DOCKER_HOST))
        if r.returncode != 0:
            print("  (db: " + (r.stderr.decode(errors="replace").strip()[:120] or "sync failed") + ")")
            return False
        print("  (db: users table synced)")
        return True
    except Exception as e:  # noqa: BLE001 — mirror must never block account ops
        print(f"  (db: sync skipped — {e})")
        return False


def main(argv):
    if not argv:
        print(__doc__.strip())
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "list":
        env = read_env()
        accs = parse_accounts(env.get("ACCOUNTS", ""))
        admins = [a.strip() for a in env.get("ADMINS", "").split(",") if a.strip()]
        if not accs:
            print("no accounts (nobody can log in while LIVE=true)")
        for u in sorted(accs):
            print(f"  {u}{'  (admin)' if u in admins else ''}")
        return 0
    if cmd in ("add", "rm"):
        admin_flag = False
        if cmd == "add" and rest and rest[0] == "--admin":
            admin_flag = True
            rest = rest[1:]
        if len(rest) != 1 or not rest[0].replace("_", "").replace("-", "").isalnum():
            print("usage: acc.py add [--admin] <user> | acc.py rm <user>   (letters/digits/-/_)")
            return 2
        user = rest[0]
        if not ENV.is_file():
            if EXAMPLE.is_file():
                ENV.write_text(EXAMPLE.read_text())
                print(f"created {ENV} from .env.example")
            else:
                ENV.write_text("LIVE=true\nLOCAL_KEY=\nADMIN_TOTP_SECRET=\nACCOUNTS=\nADMINS=admin\n")
                print(f"created {ENV}")
        env = read_env()
        accs = parse_accounts(env.get("ACCOUNTS", ""))
        admins = [a.strip() for a in env.get("ADMINS", "").split(",") if a.strip()]
        if cmd == "rm":
            if user not in accs:
                print(f"no such account: {user}")
                return 1
            del accs[user]
            admins = [a for a in admins if a != user]
            env["ADMINS"] = ",".join(admins) or "admin"
        else:
            pw1 = getpass.getpass(f"password for {user}: ")
            pw2 = getpass.getpass("repeat:              ")
            if pw1 != pw2 or not pw1:
                print("passwords differ or empty — not saved")
                return 1
            salt = secrets.token_hex(8)
            digest = hashlib.sha1((salt + pw1).encode()).hexdigest()
            accs[user] = (salt, digest)
            if admin_flag and user not in admins:
                admins.append(user)
            # plain re-add keeps any existing admin status untouched
            env["ADMINS"] = ",".join(admins)
        env["ACCOUNTS"] = render_accounts(accs)
        write_env(env)
        print(f"{'removed' if cmd == 'rm' else 'saved'} {user} in {ENV.name}")
        db_sync(user, salt if cmd == "add" else "", digest if cmd == "add" else "",
                is_admin=user in admins, delete=(cmd == "rm"))
        return 0
    print(__doc__.strip())
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))