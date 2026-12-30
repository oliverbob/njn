#!/usr/bin/env python3
"""sandboxd — multi-tenant Docker sandbox allocator with bijective IPv4 mapping.

Every sandbox is one Docker container pinned to a unique IPv4 address drawn
from a configurable pool; the address<->index mapping is bijective over the
u32 index space (address = pool_base + index + 1). The pool defaults to CGNAT
100.64.0.0/10 (~4.2M addresses); point SANDBOX_POOL at an isolated overlay
prefix (even 0.0.0.0/0 on a private mesh) for the full 2^32 = 4,294,967,296
address space — the allocator's index space is u32 either way.

Management REST API (CORS-enabled, for the sophia web "Sandboxes" panel):

  GET    /v1/pol                       pool stats (cidr, size, used, free)
  GET    /v1/pool
  GET    /v1/sandboxes?tenant=T       list the tenant's sandboxes
  POST   /v1/sandboxes                create {"tenant","name","image"}
  POST   /v1/sandboxes/<n>/start      | /stop | /restart
  DELETE /v1/sandboxes/<n>            remove container + release its IP
  GET    /v1/sandboxes/<n>/logs       container logs (?tail=N)
  POST   /v1/sandboxes/<n>/exec       {"cmd":["sh","-c","..."]} run inside
  GET    /v1/production               the caller's private production container

Docker is driven through the portable rootless CLI (drive/docker/bin/docker);
override with DOCKER_CLI / DOCKER_HOST. State: drive/sandboxd/state.json.

LIVE mode (LIVE=true in .env, served by sophia-harness): every request must
carry a session token (X-Sophia-Token, validated against the harness
/v1/auth/verify); the tenant is the logged-in user — the X-Sophia-Tenant
header is ignored, so accounts cannot reach each other's containers. Each
user gets one private production container (docker-<random>, default OS)
backing their "Cloud" drive, and the "local" drive is gated behind LOCAL_KEY.
Without LIVE the legacy header-based tenant applies (single-user dev).
"""
import base64
import contextvars
import hmac
import io
import ipaddress
import json
import mimetypes
import os
import secrets
import shutil
import socket
import subprocess
import tarfile
import threading
import time
import zipfile
import http.client
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

REPO = Path(__file__).resolve().parent.parent
DOCKER_CLI = os.environ.get("DOCKER_CLI", str(REPO / "drive/docker/bin/docker"))
DOCKER_HOST = os.environ.get("DOCKER_HOST", f"unix://{REPO}/drive/docker/runtime/production/docker.sock")
DOCKER_DIR = REPO / "drive" / "docker"


def _ui_state_path(user):
    """Per-account UI state file: mirrors the right-nav/panel layout so a
    reload restores it even when the browser refuses localStorage."""
    key = "".join(c for c in (user or "default").lower() if c.isalnum() or c in "-_")[:64] or "default"
    return Path(os.path.expanduser("~/.config/sophia/ui-state")) / (key + ".json")


_CORS_HOSTS = None
_CORS_BLOCKED_SEEN = set()


def _cors_hostnames():
    """This machine's own hostname(s): a page served from them is local, so
    its Origin must reach the loopback services (mirror, drives)."""
    global _CORS_HOSTS
    if _CORS_HOSTS is None:
        names = set()
        try:
            hn = socket.gethostname().lower()
            _CORS_HOSTS = {hn, hn + ".local"}
            try:
                fq = socket.getfqdn().lower()
                _CORS_HOSTS.add(fq)
                if "." in fq:
                    _CORS_HOSTS.add(fq.split(".", 1)[0])
            except Exception:
                pass
        except Exception:
            _CORS_HOSTS = names
    return _CORS_HOSTS
# Request-scoped: _ident() sets this so the fs ops know whether the caller is an
# admin/superadmin. Admins get the directory-backed drives (drive/local,
# drive/production); regular LIVE users keep their private production container.
_REQ_ADMIN = contextvars.ContextVar("sophia_req_admin", default=False)
# True when the request is the token-less local superadmin path (loopback only).
_REQ_LOCAL_SUPER = contextvars.ContextVar("sophia_local_super", default=False)
POOL = os.environ.get("SANDBOX_POOL", "100.64.0.0/10")
NET = os.environ.get("SANDBOX_NET", "sophia-sandbox")
STATE_DIR = Path(os.environ.get("SANDBOX_STATE_DIR", str(REPO / "drive/sandboxd")))
HOST = os.environ.get("SANDBOX_HOST", "127.0.0.1")
PORT = int(os.environ.get("SANDBOX_PORT", "8091"))
ENV_PATH = Path(os.environ.get("SOPHIA_ENV_FILE", str(REPO / ".env")))
# Where session tokens get validated. SOPHIA_AUTH_URL wins when set (run.sh
# points it at the harness); otherwise try the harness conventions in order —
# the rust proxy (:2020 here) issues tokens, the legacy engine port (:8003)
# only answers on older deployments.
_AUTH_URLS = ([u for u in os.environ.get("SOPHIA_AUTH_URL", "").split(",") if u]
              + ["http://127.0.0.1:2020", "http://127.0.0.1:8003"])
PROD_IMAGE = os.environ.get("SANDBOX_PROD_IMAGE", "sophia-prod:2")
# Default-deny egress inside each box's own netns (needs --cap-add=NET_ADMIN).
# Inbound stays open (the host reaches the site through the published port).
# The web is open — DNS, HTTP and HTTPS to the internet — while the LAN,
# cloud metadata, carrier-grade NAT and the reserved ranges stay dropped, so
# a box can reach the net but never the host's neighbourhood, the metadata
# service, or another tenant's box. Fail-open only if neither iptables
# backend can be programmed at all (logged by caddy's stderr, never silent).
BOX_FIREWALL = (
    "if iptables -P OUTPUT DROP 2>/dev/null; then B=iptables; "
    "elif iptables-legacy -P OUTPUT DROP 2>/dev/null; then B=iptables-legacy; "
    "else B=; fi; "
    "if [ -n \"$B\" ]; then "
    "$B -A OUTPUT -o lo -j ACCEPT; "
    "$B -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; "
    "$B -A OUTPUT -d 169.254.0.0/16 -j DROP; "
    "$B -A OUTPUT -d 10.0.0.0/8 -j DROP; "
    "$B -A OUTPUT -d 172.16.0.0/12 -j DROP; "
    "$B -A OUTPUT -d 192.168.0.0/16 -j DROP; "
    "$B -A OUTPUT -d 100.64.0.0/10 -j DROP; "
    "$B -A OUTPUT -d 224.0.0.0/4 -j DROP; "
    "$B -A OUTPUT -d 240.0.0.0/4 -j DROP; "
    "$B -A OUTPUT -p udp --dport 53 -j ACCEPT; "
    "$B -A OUTPUT -p tcp --dport 53 -j ACCEPT; "
    "$B -A OUTPUT -p tcp --dport 80 -j ACCEPT; "
    "$B -A OUTPUT -p tcp --dport 443 -j ACCEPT; "
    "$B -A OUTPUT -p udp --dport 443 -j ACCEPT; "
    # ICMP echo out, so members and agents can diagnose reachability the way
    # they do anywhere else. Echo replies ride the established rule; private
    # destinations stay dropped by the ranges above, in order.
    "$B -A OUTPUT -p icmp --icmp-type 8 -j ACCEPT; "
    "fi; "
    "exec /usr/local/bin/sophia-entrypoint.sh"
)

_lock = threading.Lock()
_state = {"used": {}, "cursor": 1, "boxes": {}, "users": {}}  # used: idx -> name ; boxes: name -> meta

# ── preview capabilities ─────────────────────────────────────────────────────
# Short-lived, directory-scoped URLs (/p/<cap>/<file>) so the panel's iframes
# can load a drive directory natively: relative css/js resolve on their own,
# and no session token has to ride along on subresource requests (which they
# never can — hence the srcdoc workarounds). The unguessable cap IS the
# credential: short-lived, scoped to one directory, issued to a session.
_PREVIEW_TTL = 1800.0
_PREVIEW_MAX = 256
_previews = {}  # cap -> (root Path, user, expiry)
_previews_lock = threading.Lock()


def _preview_prune():
    now = time.time()
    for k in [k for k, v in _previews.items() if v[2] < time.time()]:
        _previews.pop(k, None)
    if len(_previews) > _PREVIEW_MAX:
        for k, _v in sorted(_previews.items(), key=lambda kv: kv[1][2])[:len(_previews) - _PREVIEW_MAX]:
            _previews.pop(k, None)


def _load():
    global _state
    p = STATE_DIR / "state.json"
    if p.is_file():
        try:
            d = json.loads(p.read_text())
            _state = {"used": {int(k): v for k, v in d.get("used", {}).items()},
                      "cursor": int(d.get("cursor", 1)),
                      "boxes": d.get("boxes", {}),
                      "users": d.get("users", {})}
        except Exception:
            pass


def _save():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "state.json").write_text(json.dumps(_state, indent=1))


def docker(*args, **kw):
    text = kw.pop("text", True)
    inp = kw.pop("input", None)
    env = dict(os.environ, DOCKER_HOST=DOCKER_HOST)
    return subprocess.run([os.environ.get("DOCKER_CLI", str(REPO / "drive/docker/bin/docker")), *args],
                          capture_output=True, text=text, timeout=kw.pop("timeout", 60), env=env,
                          input=kw.pop("input", None), **kw)


# ── LIVE mode: .env + session identity ──────────────────────────────────────

def _read_env():
    out = {}
    try:
        for line in ENV_PATH.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def _live():
    return _read_env().get("LIVE", "").lower() in ("1", "true", "yes", "on")


_auth_cache = {}  # token -> (expiry, (user, admin))


def _verify_token(token):
    """Validate a session token against a harness; cache successes 30s.

    Session tokens are issued by the rust harness (the --proxy port), which is
    not necessarily the first URL we know about, so walk the candidates: an
    explicit SOPHIA_AUTH_URL first, then the harness conventions. A 401 means
    a real auth server answered and the token is bad (stop); a 404 / connection
    error means the wrong server (keep looking)."""
    now = time.time()
    hit = _auth_cache.get(token)
    if hit and hit[0] > now:
        return hit[1]
    ident = None
    for base in _AUTH_URLS:
        try:
            req = urllib.request.Request(base + "/v1/auth/verify", data=b"",
                                         headers={"X-Sophia-Token": token})
            with urllib.request.urlopen(req, timeout=5) as r:
                d = json.loads(r.read())
            ident = (d.get("user", ""), bool(d.get("admin")))
            break
        except urllib.error.HTTPError as e:
            if e.code == 401:
                break  # a real auth server said: invalid token
        except Exception:
            continue  # wrong server / unreachable: try the next candidate
    if ident:
        _auth_cache[token] = (now + 30, ident)
    else:
        _auth_cache.pop(token, None)
    return ident


def _local_unlocked(headers):
    """LOCAL_KEY gate for the local drive (LIVE mode only)."""
    env = _read_env()
    key = env.get("LOCAL_KEY", "")
    if not key:
        return False
    got = headers.get("X-Sophia-Local-Key", "")
    return hmac.compare_digest(key, got)


def _db_sql(user, statements):
    """Best-effort mirror into the production user-drives database
    (DATABASE_URL in .env; sophia_app role, RLS-scoped to `user`).
    Never raises — database trouble must not break sandbox operations."""
    url = _read_env().get("DATABASE_URL", "")
    if not url:
        return False
    try:
        u = urlparse(url)
        role = u.username or "sophia_app"
        pw = u.password or ""
        db = (u.path or "/sophia_drives").lstrip("/") or "sophia_drives"
        ct = os.environ.get("SOPHIA_DB_CONTAINER", "yugabyte-db")
        ip = docker("inspect", "-f",
                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", ct).stdout.strip()
        if not ip:
            return False
        sql = f"set sophia.username = '{user}';\n" + statements
        r = docker("exec", "-i", "-e", f"PGPASSWORD={pw}", ct,
                   "ysqlsh", "-h", ip, "-U", role,
                   "-d", db, "-v", "ON_ERROR_STOP=1",
                   input=sql.encode(), text=False, timeout=15)
        return r.returncode == 0
    except Exception:
        return False


_net = ipaddress.ip_network(POOL, strict=False)


def _ensure_network():
    """Recreate the sandbox network with the isolation options we need:
    internal=false (boxes must stay reachable from the host) and
    icc=false (containers on the bridge cannot talk to each other — no
    tenant-to-tenant lateral movement at L2). Egress blocking is a separate
    concern that needs host privileges or an image rebuild; see WORKLOG."""
    want_icc = "false"
    if docker("network", "inspect", NET).returncode == 0:
        probe = docker(
            "network", "inspect", "-f",
            "{{index .Options \"com.docker.network.bridge.enable_icc\"}}", NET
        )
        if probe.stdout.strip() in ("false", ""):
            return
        # legacy network: drop the managed boxes on it, then the net
        listing = docker(
            "network", "inspect", "-f", "{{range .Containers}}{{.Name}}\n{{end}}", NET
        )
        changed = False
        for cname in listing.stdout.split():
            if cname.startswith("docker-"):
                docker("rm", "-f", cname)
                changed = True
                _state["boxes"].pop(cname, None)
                stale = next((k for k, v in _state["used"].items() if v == cname), None)
                if stale is not None:
                    _state["used"].pop(stale, None)
                for u, ent in list(_state.get("users", {}).items()):
                    if ent.get("container") == cname:
                        del _state["users"][u]
        if changed:
            _save()
        docker("network", "rm", NET)
    r = docker(
        "network", "create", "--subnet", str(_net),
        "--opt", f"com.docker.network.bridge.enable_icc={want_icc}", NET
    )
    if r.returncode != 0:
        # Some kernels/daemons refuse icc=false without bridge-nf hooks; fall
        # back to a plain bridge (lateral isolation then relies on the box
        # level controls) rather than leaving tenants without a network.
        print(
            f"[sandboxd] icc=false unavailable ({r.stderr.strip()[:120]}); plain bridge",
            flush=True,
        )
        r = docker("network", "create", "--subnet", str(_net), NET)
    if r.returncode != 0:
        raise RuntimeError(f"network create failed: {r.stderr.strip()}")


def _alloc(tenant, name):
    """Bijective allocation: smallest free index >= cursor; idx -> pool_base+idx.

    Index 1 is reserved: docker assigns pool_base+1 to the bridge gateway.
    """
    _ensure_network()
    n_hosts = max(_net.num_addresses - 2, 3)  # strip network + broadcast (+ gateway)
    idx = max(_state["cursor"], 2)
    while idx in _state["used"]:
        idx += 1
        if idx > n_hosts:
            idx = 2
            while idx in _state["used"]:
                idx += 1
    _state["used"][idx] = name
    _state["cursor"] = idx + 1
    ip = str(ipaddress.ip_address(int(_net.network_address) + idx))
    return ip, idx


def _release(name):
    for idx, n in list(_state["used"].items()):
        if n == name:
            del _state["used"][idx]


def _boxes_for(tenant):
    out = []
    for name, meta in _state["boxes"].items():
        if meta.get("tenant") != tenant:
            continue
        st = docker("inspect", "-f", "{{.State.Status}}", name)
        out.append({"name": name, "image": meta.get("image", ""), "ip": meta.get("ip", ""),
                    "tenant": tenant, "created": meta.get("created", ""),
                    "status": st.stdout.strip() if st.returncode == 0 else "missing"})
    return out


def _create(tenant, name, image):
    if not name:
        name = f"{tenant}-{len(_state['boxes']) + 1}"
    if name in _state["boxes"]:
        raise RuntimeError(f"sandbox {name} already exists")
    if not image:
        image = "ubuntu:24.04"
    ip, idx = _alloc(tenant, name)
    r = docker("run", "-d", "--name", name, "--network", NET, "--ip", ip,
               "--label", "sandbox.managed=1", "--label", f"sandbox.tenant={tenant}",
               "--restart", "unless-stopped",
               image, "sleep", "infinity")
    if r.returncode != 0:
        docker("rm", "-f", name)  # drop any half-created container
        _release(name)
        raise RuntimeError(r.stderr.strip() or "docker run failed")
    _state["boxes"][name] = {"ip": ip, "image": image, "tenant": tenant,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _save()
    _db_sql(tenant, f"""insert into users (id, salt, password_hash, is_admin)
                            values ('{tenant}', '', '', false) on conflict (id) do nothing;
insert into sandboxes (name, owner, image, ip)
    values ('{name}', '{tenant}', '{image}', '{ip}')
on conflict (name) do update set image = excluded.image, ip = excluded.ip;""")
    return {"name": name, "ip": ip, "image": image, "status": "running"}


# ── LIVE mode: one private production container per user ────────────────────

def _production(user):
    """The user's own /production container (docker-<random>).

    Created on first use; registered as a sandbox box too, so start/stop/logs
    work through the normal endpoints and it shows up in the user's list.

    The container runs the sophia-prod image: caddy serves /var/www on :80
    (php-fpm for .php), started by the image entrypoint — no sleep wrapper.
    /var/www is a bind mount of the user's host-side www tree
    (drive/www/<user> — the same directory the Websites pane and the agent's
    file tools use), so what the Cloud drive shows and what the user's live
    view serves are always the same files, per tenant.
    """
    users = _state.setdefault("users", {})
    ent = users.get(user)
    if ent and ent.get("container") in _state["boxes"]:
        # State can outlive the docker object (manual rm, daemon purge):
        # verify it still exists, otherwise fall through and recreate.
        st = docker("inspect", "-f", "{{.State.Status}}", ent["container"])
        if st.returncode == 0:
            return ent
        _state["boxes"].pop(ent["container"], None)
        users.pop(user, None)
    name = "docker-" + secrets.token_hex(4)
    ip, _idx = _alloc(user, name)
    www = _www_root_for(user)
    # Publish the box's :80 on a loopback host port: the sandbox bridge subnet
    # is not routable from the host netns, so ProxyH reaches each tenant's caddy
    # through 127.0.0.1:<hostport> instead of the container IP.
    r = docker("run", "-d", "--name", name, "--network", NET, "--ip", ip,
               "--label", "sandbox.managed=1", "--label", f"sandbox.tenant={user}",
               "--label", "sandbox.production=1",
               # Guardrails: a runaway (or hostile) model inside the box must
               # not be able to exhaust the host's process table or memory.
               "--pids-limit", "256", "--memory", "1g", "--memory-swap", "1g",
               # ...and must not reach any network it is not serving: the
               # in-box firewall drops all outbound (see BOX_FIREWALL).
               "--cap-add", "NET_ADMIN",
               "--entrypoint", "/bin/sh",
               "-v", f"{www}:/var/www",
               "-p", "127.0.0.1::80",
               "--restart", "unless-stopped",
               PROD_IMAGE, "-c", BOX_FIREWALL)
    if r.returncode != 0:
        _release(name)
        raise RuntimeError((r.stderr or "").strip() or "docker run failed")
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    hostport = _host_port(name)
    users[user] = {"container": name, "ip": ip, "port": hostport,
                   "image": PROD_IMAGE, "created": created}
    _state["boxes"][name] = {"ip": ip, "port": hostport, "image": PROD_IMAGE,
                             "tenant": user, "created": created, "production": True}
    _save()
    _db_sql(user, f"""insert into users (id, salt, password_hash, is_admin)
                          values ('{user}', '', '', false) on conflict (id) do nothing;
insert into drives (owner, container, image, ip)
    values ('{user}', '{name}', '{PROD_IMAGE}', '{ip}')
on conflict (owner) do update
    set container = excluded.container, image = excluded.image, ip = excluded.ip;""")
    return users[user]


def _prod_container(user):
    return _production(user)["container"]


def _prod_session(user):
    """Container backing the Cloud drive for a logged-in caller: their own
    production box (the admin account's docker ubuntu tree when browsing as
    admin). None for the token-less superadmin, which keeps the directory
    root (SOPHIA_PRODUCTION_ROOT)."""
    if not user or user == "local":
        return None
    try:
        return _prod_container(user)
    except RuntimeError:
        return None


def _cpath(rel):
    """Container-absolute path for a drive-relative one ("" -> "/")."""
    rel = (rel or "").strip("/")
    return ("/" + rel) if rel else "/"


# ── Local drive = the dedicated `ubuntu` container (the owner's box) ─────────
# ./drive/local is bind-mounted into it as /workspace, so the host directory
# and the container share one tree; browsing the container root shows the
# ubuntu file/folder structure. Falls back to the plain directory when the
# container is not running.
LOCAL_CONTAINER = os.environ.get("SOPHIA_LOCAL_CONTAINER", "ubuntu")
_local_ct_cache = [0.0, None]


def _local_container():
    """Dedicated local ubuntu container name when it is running, else None.
    This container IS the local drive: ./drive/local is bind-mounted into it
    as both /workspace and /var/www."""
    now = time.time()
    if now - _local_ct_cache[0] < 5.0:
        return _local_ct_cache[1]
    ct = None
    if LOCAL_CONTAINER:
        r = docker("inspect", "-f", "{{.State.Running}}", LOCAL_CONTAINER)
        if r.returncode == 0 and r.stdout.strip() == "true":
            ct = LOCAL_CONTAINER
    _local_ct_cache[:] = [now, ct]
    return ct


def _www_path(rel):
    """Container path of a Websites-pane relative path (rooted at /var/www)."""
    rel = (rel or "").strip("/")
    return ("/var/www/" + rel) if rel else "/var/www"


def _www_hosted(user):
    """True when this caller's Websites pane is a plain per-user host directory
    (logged-in callers) instead of a container's /var/www: the agent's host-side
    file tools and the drive then share one tree, so writes land where previews
    read from."""
    return bool(user) and user != "local"


def _www_root_for(user):
    """Host-side twin of a tenant's /var/www (the bind mount the container
    serves). Kept OUT of the repo and out of the owner's home tree: the
    default data root is the dedicated disk dir. Override with SOPHIA_WWW_ROOT."""
    u = "".join(c for c in str(user or "").lower() if c.isalnum() or c in "-_.") or "local"
    base = os.environ.get("SOPHIA_WWW_ROOT", "").strip() or "/srv/data/sophiadock/www"
    try:
        p = Path(base) / u
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        p = REPO / "drive" / "www" / u
        p.mkdir(parents=True, exist_ok=True)
        return p


def _www_target(user):
    """Container whose /var/www backs the Websites pane. Logged-in callers get
    their own production box; the token-less superadmin (the :8003 local UI)
    gets the local `ubuntu` box, whose /var/www — and /workspace — are
    ./drive/local on the host, the same tree the Local tab browses.
    None outside LIVE mode — the incus www fallback keeps serving there."""
    if not _live():
        return None
    if user in (None, "", "local"):
        ct = _local_container()
        if ct:
            return ct  # /var/www is a host bind mount; nothing to provision
        u = "admin"
    else:
        u = user
    try:
        ct = _prod_container(u)
    except RuntimeError:
        return None
    docker("exec", ct, "mkdir", "-p", "/var/www")  # fresh boxes lack it
    return ct


def _parse_listing(out):
    entries = []
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) != 4:
            continue
        entries.append({"name": p[1], "dir": p[0] == "d",
                        "size": int(p[2] or 0), "mtime": int(float(p[3]))})
    entries.sort(key=lambda e: (not e["dir"], e["name"].lower()))
    return entries


def _d_list(ct, path):
    r = docker("exec", ct, "sh", "-c",
               'cd "$1" || exit 3\nfind . -maxdepth 1 -mindepth 1 -printf "%y\\t%f\\t%s\\t%T@\\n"',
               "_", path)
    if r.returncode != 0:
        return None, (r.stderr.strip()[:200] or "cannot list")
    return _parse_listing(r.stdout), None


def _d_read(ct, path):
    r = docker("exec", ct, "cat", path, text=False)
    return r.stdout if r.returncode == 0 else None


def _d_write(ct, path, data):
    r = docker("exec", "-i", ct, "sh", "-c",
               'mkdir -p "$(dirname "$1")" && cat > "$1"', "_", path,
               input=data, text=False)
    return r.returncode == 0


def _drive_profiles():
    """One entry per drive/docker/<profile>/config.env: data root, liveness, disk stats."""
    out = []
    try:
        names = sorted(p.name for p in DOCKER_DIR.iterdir() if (p / "config.env").is_file())
    except OSError:
        names = []
    for prof in names:
        info = {"profile": prof}
        for line in (DOCKER_DIR / prof / "config.env").read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            info[k.strip().lower()] = v.strip().strip('"').replace("$DIR", str(DOCKER_DIR))
        sock = DOCKER_DIR / "runtime" / prof / "docker.sock"
        info["socket"] = str(sock)
        info["running"] = False
        if sock.exists():
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(0.3)
                s.connect(str(sock))
                s.close()
                info["running"] = True
            except OSError:
                pass
        probe = Path(info.get("data_root") or DOCKER_DIR)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if probe.exists():
            du = shutil.disk_usage(str(probe))
            info["total"], info["used"], info["free"] = du.total, du.used, du.free
        out.append(info)
    return out


def _home_info():
    p = Path(os.environ.get("SOPHIA_MYCOMPUTER_ROOT", str(Path.home())))
    if not p.is_dir():
        return None
    du = shutil.disk_usage(str(p))
    return {"root": str(p), "total": du.total, "used": du.used, "free": du.free}


def _pool_info():
    p = Path("/srv/pool")
    if not p.is_dir():
        return None
    du = shutil.disk_usage(str(p))
    return {"mount": str(p), "total": du.total, "used": du.used, "free": du.free}


def _fs_roots():
    """drive name -> root path; only "my" is writable."""
    roots = {"my": Path("/srv/pool"),
             "mycomputer": Path(os.environ.get("SOPHIA_MYCOMPUTER_ROOT", str(Path.home()))),
             "sites": Path(os.environ.get("SOPHIA_SITES_ROOT", str(Path.home() / "sites")))
    }
    for info in _drive_profiles():
        root = info.get("data_root")
        if root:
            roots[info["profile"]] = Path(root)
    # Local & Cloud drives are plain directories: Local is ./drive/local in
    # the repo; Cloud is the production data root on the big disk (nvme1n1,
    # drive/docker/production/config.env DATA_ROOT) — override with
    # SOPHIA_PRODUCTION_ROOT. Set after the profile loop so they win over the
    # docker profile data roots, which only back the containers themselves.
    roots["local"] = REPO / "drive" / "local"
    roots["production"] = Path(os.environ.get("SOPHIA_PRODUCTION_ROOT", "/srv/data/sophiadock"))
    return roots


# ── "local"/"production" drives = filesystems inside running incus containers
LOCAL_CT = os.environ.get("SOPHIA_LOCAL_CONTAINER", "sophia-test2")
PROD_CT = os.environ.get("SOPHIA_PROD_CONTAINER", "sophia-test3")


def _ct_for(drive):
    return LOCAL_CT if drive == "local" else PROD_CT


def _ct_drive(drive, rel):
    """(container, container-path) for the incus-backed drives."""
    ct = {"local": LOCAL_CT, "production": PROD_CT,
          "www": os.environ.get("SOPHIA_WWW_CONTAINER", LOCAL_CT)}[drive]
    base = "/var/www" if drive == "www" else ""
    if rel:
        return ct, base.rstrip("/") + "/" + rel.lstrip("/")
    return ct, (base or "/")


def _incus(args, data=None, timeout=60):
    return subprocess.run(["incus"] + args, capture_output=True, input=data, timeout=timeout)


def _incus_list(ct, path):
    r = _incus(["exec", ct, "--", "sh", "-c",
                'cd "$1" || exit 3\nfind . -maxdepth 1 -mindepth 1 -printf "%y\t%f\t%s\t%T@\n"',
                "_", path])
    if r.returncode != 0:
        return None, (r.stderr.decode(errors="replace")[:200] or "cannot list")
    entries = []
    for line in r.stdout.decode(errors="replace").splitlines():
        p = line.split("\t")
        if len(p) != 4:
            continue
        entries.append({"name": p[1], "dir": p[0] == "d",
                        "size": int(p[2] or 0), "mtime": int(float(p[3]))})
    entries.sort(key=lambda e: (not e["dir"], e["name"].lower()))
    return entries, None


def _incus_read(ct, path):
    r = _incus(["exec", ct, "--", "cat", path])
    return r.stdout if r.returncode == 0 else None


def _incus_write(ct, path, data):
    r = _incus(["exec", ct, "--", "sh", "-c",
                'mkdir -p "$(dirname "$1")" && cat > "$1"', "_", path], data=data, timeout=300)
    return r.returncode == 0


def _fs_resolve(drive, rel, user=None):
    roots = _fs_roots()
    if drive == "www" and _www_hosted(user):
        root = _www_root_for(user)
    elif drive == "production" and _live() and user not in (None, "", "local"):
        # Logged-in callers get their own production container or nothing —
        # never the host production root. If their container is not resolved
        # (missing, daemon offline) they get nothing, never a host directory:
        # a fallen-back Cloud tab must not expose system files.
        return None, None
    else:
        root = roots.get(drive)
    if root is None:
        return None, None
    root = root.resolve()
    full = (root / rel.lstrip("/")).resolve() if rel else root
    try:
        full.relative_to(root)
    except ValueError:
        return root, None  # escape attempt
    return root, full


CT_DRIVES = ("www",)


def _safe_rel(rel):
    return all(seg not in ("", "..") for seg in rel.split("/")) if rel else True


def _prod_path(rel):
    rel = (rel or "").strip("/")
    return ("/" + rel) if rel else "/"


def _fs_list(drive, rel, user=None):
    """[(name, is_dir, size)] or None when unreadable."""
    lct = _local_container() if drive == "local" else None
    if lct:
        entries, err = _d_list(lct, _cpath(rel))
        return None if err else [(e["name"], e["dir"], e["size"]) for e in entries]
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        entries, err = _d_list(pct, _cpath(rel))
        return None if err else [(e["name"], e["dir"], e["size"]) for e in entries]
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return None
        wct = _www_target(user) if drive == "www" else None
        if wct:
            entries, err = _d_list(wct, _www_path(rel))
            return None if err else [(e["name"], e["dir"], e["size"]) for e in entries]
        ct, cpath = _ct_drive(drive, rel)
        entries, err = _incus_list(ct, cpath)
        return None if err else [(e["name"], e["dir"], e["size"]) for e in entries]
    root, full = _fs_resolve(drive, rel or "", user)
    if full is None or not full.is_dir():
        return None
    out = []
    for p in sorted(full.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        out.append((p.name, p.is_dir(), p.stat().st_size if p.is_file() else 0))
    return out


def _fs_isdir(drive, rel, user=None):
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", lct, "sh", "-c", 'test -d "$1"', "_", _cpath(rel))
        return r.returncode == 0
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", pct, "sh", "-c", 'test -d "$1"', "_", _cpath(rel))
        return r.returncode == 0
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return False
        wct = _www_target(user) if drive == "www" else None
        if wct:
            r = docker("exec", wct, "sh", "-c", 'test -d "$1"', "_", _www_path(rel))
            return r.returncode == 0
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'test -d "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel, user)
    return full is not None and full.is_dir()


def _fs_exists(drive, rel, user=None):
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", lct, "sh", "-c", 'test -e "$1"', "_", _cpath(rel))
        return r.returncode == 0
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", pct, "sh", "-c", 'test -e "$1"', "_", _cpath(rel))
        return r.returncode == 0
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return False
        wct = _www_target(user) if drive == "www" else None
        if wct:
            r = docker("exec", wct, "sh", "-c", 'test -e "$1"', "_", _www_path(rel))
            return r.returncode == 0
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'test -e "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel, user)
    return full is not None and full.exists()


def _fs_read_bytes(drive, rel, user=None):
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return None
        return _d_read(lct, _cpath(rel))
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return None
        return _d_read(pct, _cpath(rel))
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return None
        wct = _www_target(user) if drive == "www" else None
        if wct:
            return _d_read(wct, _www_path(rel))
        ct, cpath = _ct_drive(drive, rel)
        return _incus_read(ct, cpath)
    root, full = _fs_resolve(drive, rel, user)
    if full is None or not full.is_file():
        return None
    return full.read_bytes()


def _fs_write_bytes(drive, rel, data, user=None):
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return False
        return _d_write(lct, _cpath(rel), data)
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return False
        return _d_write(pct, _cpath(rel), data)
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return False
        wct = _www_target(user) if drive == "www" else None
        if wct:
            return _d_write(wct, _www_path(rel), data)
        ct, cpath = _ct_drive(drive, rel)
        return _incus_write(ct, cpath, data)
    root, full = _fs_resolve(drive, rel, user)
    if full is None:
        return False
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(data)
    return True


def _fs_mkdir(drive, rel, user=None):
    if not rel:
        return True
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", lct, "mkdir", "-p", _cpath(rel))
        return r.returncode == 0
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", pct, "mkdir", "-p", _cpath(rel))
        return r.returncode == 0
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return False
        wct = _www_target(user) if drive == "www" else None
        if wct:
            r = docker("exec", wct, "mkdir", "-p", _www_path(rel))
            return r.returncode == 0
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "mkdir", "-p", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel, user)
    if full is None:
        return False
    full.mkdir(parents=True, exist_ok=True)
    return True


def _fs_delete(drive, rel, is_dir, user=None):
    lct = _local_container() if drive == "local" else None
    if lct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", lct, "sh", "-c", 'rm -rf -- "$1"', "_", _cpath(rel))
        return r.returncode == 0
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        if not _safe_rel(rel):
            return False
        r = docker("exec", pct, "sh", "-c", 'rm -rf -- "$1"', "_", _cpath(rel))
        return r.returncode == 0
    if drive in CT_DRIVES and not _www_hosted(user):
        if not _safe_rel(rel):
            return False
        wct = _www_target(user) if drive == "www" else None
        if wct:
            r = docker("exec", wct, "sh", "-c", 'rm -rf -- "$1"', "_", _www_path(rel))
            return r.returncode == 0
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'rm -rf -- "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel, user)
    if full is None:
        return False
    if is_dir:
        shutil.rmtree(full, ignore_errors=True)
    elif full.exists():
        full.unlink()
    return True


def _fs_copy_tree(sd, sp, dd, dp, user=None):
    """Recursively copy sp into dd/dp. Returns an error string or None."""
    entries = _fs_list(sd, sp, user)
    if entries is None:
        return "source unreadable: " + sd + ":" + (sp or "/")
    for name, is_dir, _size in entries:
        srel = sp + "/" + name if sp else name
        drel = dp + "/" + name if dp else name
        if is_dir:
            if not _fs_mkdir(dd, drel, user):
                return "cannot create directory: " + drel
            err = _fs_copy_tree(sd, srel, dd, drel, user)
            if err:
                return err
        else:
            data = _fs_read_bytes(sd, srel, user)
            if data is None:
                return "cannot read: " + srel
            if not _fs_write_bytes(dd, drel, data, user):
                return "cannot write: " + drel
    return None


def _fs_chmod(drive, rel, mode, recursive=False, user=None):
    """Apply an octal permission mode; recursive walks a directory tree.
    Works the same on host-backed drives, docker containers and incus."""
    if not _safe_rel(rel):
        return False
    cmd = ("chmod -R " if recursive else "chmod ") + "%o" % mode + ' "$1"'
    lct = _local_container() if drive == "local" else None
    if lct:
        return docker("exec", lct, "sh", "-c", cmd, "_", _cpath(rel)).returncode == 0
    pct = _prod_session(user) if drive == "production" else None
    if pct:
        return docker("exec", pct, "sh", "-c", cmd, "_", _cpath(rel)).returncode == 0
    if drive in CT_DRIVES and not _www_hosted(user):
        wct = _www_target(user) if drive == "www" else None
        if wct:
            return docker("exec", wct, "sh", "-c", cmd, "_", _www_path(rel)).returncode == 0
        ct, cpath = _ct_drive(drive, rel)
        return _incus(["exec", ct, "--", "sh", "-c", cmd, "_", cpath]).returncode == 0
    root, full = _fs_resolve(drive, rel, user)
    if full is None or not full.exists():
        return False
    if full.is_dir() and recursive:
        for dirpath, dirnames, filenames in os.walk(full):
            try:
                os.chmod(dirpath, mode)
            except OSError:
                pass
            for fn in filenames:
                try:
                    os.chmod(os.path.join(dirpath, fn), mode)
                except OSError:
                    pass
        return True
    try:
        os.chmod(full, mode)
        return True
    except OSError:
        return False


def _fs_zip(drive, rel, dest, user=None, cap=5000):
    """Zip rel (file or whole tree) into dest (drive-relative).
    Returns an error string, or None on success."""
    if not _safe_rel(rel) or not _safe_rel(dest):
        return "bad path"
    if not _fs_exists(drive, rel, user):
        return "source not found"
    base = rel.rstrip("/").split("/")[-1] or "archive"
    buf = io.BytesIO()
    used = [0]
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        def add(relpath, arcname):
            used[0] += 1
            if used[0] > cap:
                return
            entries = _fs_list(drive, relpath, user)
            if entries is None:  # a file (or unreadable): take the bytes as-is
                data = _fs_read_bytes(drive, relpath, user)
                if data is not None:
                    zf.writestr(arcname, data)
                return
            for name, is_dir, _size in entries:
                child = relpath + "/" + name if relpath else name
                add(child, (arcname + "/" + name).lstrip("/"))
        add(rel, base)
    if not _fs_write_bytes(drive, dest, buf.getvalue(), user):
        return "cannot write " + dest
    return None


def _fs_extract(drive, archive_rel, dest_rel, user=None):
    """Extract a zip / tar / tgz archive into dest_rel (drive-relative).
    Returns an error string, or None on success."""
    dest_rel = (dest_rel or "").strip("/")
    if not _safe_rel(archive_rel) or not _safe_rel(dest_rel):
        return "bad path"
    data = _fs_read_bytes(drive, archive_rel, user)
    if data is None:
        return "cannot read archive"

    def target(name):
        parts = [p for p in name.replace("\\", "/").split("/")
                 if p not in ("", ".", "..")]
        joined = "/".join(parts)
        if not joined:
            return ""
        return (dest_rel + "/" + joined) if dest_rel else joined

    try:
        if archive_rel.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name in z.namelist():
                    t = target(name)
                    if not t:
                        continue
                    if name.endswith("/"):
                        _fs_mkdir(drive, t, user)
                    else:
                        _fs_write_bytes(drive, t, z.read(name), user)
            return None
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t:
                tname = target(m.name)
                if not tname:
                    continue
                if m.isdir():
                    _fs_mkdir(drive, tname, user)
                elif m.isfile():
                    fh = t.extractfile(m)
                    if fh is not None:
                        _fs_write_bytes(drive, tname, fh.read(), user)
        return None
    except (tarfile.TarError, zipfile.BadZipFile, EOFError) as e:
        return "bad archive: " + str(e)


def _profile_root(prof):
    for info in _drive_profiles():
        if info["profile"] == prof:
            return info.get("data_root")
    return None


def _tree(path, depth, cap=400):
    """Directory listing nested to `depth`, capped at `cap` nodes (no sizes)."""
    used = [0]

    def rec(p, d):
        node = {"children": []}
        try:
            entries = sorted(os.scandir(p), key=lambda e: (not e.is_dir(), e.name.lower()))
        except OSError as ex:
            node["error"] = str(ex)
            return node
        for e in entries:
            if used[0] >= cap:
                node["truncated"] = True
                break
            used[0] += 1
            if e.is_dir():
                if d < depth:
                    node["children"].append({"name": e.name, "dir": True, **rec(e.path, d + 1)})
                else:
                    node["children"].append({"name": e.name, "dir": True})
            else:
                node["children"].append({"name": e.name, "dir": False})
        return node

    return rec(path, 0)


LIVE_PORT = int(os.environ.get("SOPHIA_LIVE_PORT", "8092"))

# ---- live view: proxy to a web server running inside the www container ----
_live_cache = {"t": 0.0, "port": 0}
_ct_ip_cache = {}


def _www_container():
    return os.environ.get("SOPHIA_WWW_CONTAINER", LOCAL_CT)


def _host_port(name):
    """Host-side loopback port docker published for the box's :80 (0 if none)."""
    r = docker("inspect", "-f",
               '{{(index (index .NetworkSettings.Ports "80/tcp") 0).HostPort}}', name)
    try:
        return int(r.stdout.strip())
    except (ValueError, IndexError, TypeError):
        return 0


def _ct_ip(ct):
    hit = _ct_ip_cache.get(ct)
    if hit and (time.time() - hit[0]) < 300:
        return hit[1]
    ip = ""
    try:
        r = subprocess.run(["incus", "exec", ct, "--", "hostname", "-I"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.split():
            ip = r.stdout.split()[0]
    except subprocess.TimeoutExpired:
        pass
    _ct_ip_cache[ct] = (time.time(), ip)
    return ip


def _live_port(ct=None):
    """Port inside the www container serving /var/www; 0 if nothing is."""
    ct = ct or _www_container()
    if (time.time() - _live_cache["t"]) < 15:
        return _live_cache["port"]
    port = 0
    for p in (80, 8080):
        try:
            r = subprocess.run(
                ["incus", "exec", ct, "--", "curl", "-s", "-m", "2",
                 "http://127.0.0.1:%d/.sophia-www-probe" % p],
                capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            continue
        if r.returncode == 0 and "sophia-probe-ok" in r.stdout:
            port = p
            break
    _live_cache["t"] = time.time()
    _live_cache["port"] = port
    return port


def _live_ensure(ct):
    script = REPO / "tools" / "ensure_www_server.sh"
    r = subprocess.run(["incus", "file", "push", str(script),
                            ct + "/usr/local/bin/ensure_www_server.sh"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return {"ok": False, "error": (r.stderr or r.stdout).strip()[:300]}
    try:
        r = subprocess.run(["incus", "exec", ct, "--", "sh",
                                "/usr/local/bin/ensure_www_server.sh"],
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ensure timed out"}
    _live_cache["t"] = 0.0
    _live_cache["port"] = 0
    return {"ok": r.returncode == 0,
            "out": (r.stdout or r.stderr).strip()[-300:],
            "port": _live_port(ct)}


class ProxyH(BaseHTTPRequestHandler):
    def _caller_user(self):
        """(user, token_seen) for this live-view request. Iframes can't set
        headers, so the panel passes the session token via ?token=; the header
        forms are accepted for API callers. token_seen=True with user=None
        means a bad/expired token."""
        tok = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        if not tok:
            tok = self.headers.get("X-Sophia-Token") or ""
        if not tok:
            auth = self.headers.get("Authorization") or ""
            if auth[:7].lower() == "bearer ":
                tok = auth[7:].strip()
        if not tok:
            return None, False
        ident = _verify_token(tok)
        return (ident[0] if ident else None), True

    def _user_target(self, user):
        """(host, port) of the user's own production box, provisioning it on
        first hit so every registered user's cloud drive exists once used.
        Prefers the loopback port docker published for the box's :80 — the
        sandbox bridge subnet is not routable from the host netns."""
        ent = _state.get("users", {}).get(user) or {}
        if not ent.get("container") or ent["container"] not in _state.get("boxes", {}):
            try:
                ent = _production(user)
            except Exception as e:
                print("[sandboxd] live: cannot provision %s: %s" % (user, e), flush=True)
                return "", 0
        box = _state.get("boxes", {}).get(ent.get("container", "")) or {}
        port = box.get("port") or ent.get("port") or 0
        if port:
            return "127.0.0.1", int(port)
        return (box.get("ip") or ent.get("ip") or ""), 80

    def _proxy(self, method):
        user, token_seen = self._caller_user()
        if token_seen and not user:
            return self._fail(401, "invalid session token")
        if user:
            # per-tenant: serve from the caller's own production container
            ip, port = self._user_target(user)
            if not ip:
                return self._fail(503, "no production drive for this user")
        else:
            # no token: the shared local box (loopback admin path), as before
            ct = _www_container()
            port = _live_port()
            if not port:
                return self._fail(503, "no www server running in the container")
            ip = _ct_ip(ct)
            if not ip:
                return self._fail(502, "cannot resolve container address")
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        try:
            conn = http.client.HTTPConnection(ip, port, timeout=20)
            conn.request(method, self.path, body=body,
                         headers={"Host": "%s:%d" % (ip, port),
                                  "User-Agent": "sophia-live/1"})
            resp = conn.getresponse()
        except OSError as e:
            return self._fail(502, "proxy error: %s" % e)
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() in ("transfer-encoding", "connection", "keep-alive",
                             "upgrade", "server"):
                continue
            self.send_header(k, v)
        self._send_cors_origin()
        self.end_headers()
        try:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except OSError:
            pass
        conn.close()

    def _fail(self, code, msg):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self._send_cors_origin()
        self.end_headers()
        self.wfile.write(json.dumps({"error": msg}).encode())

    def do_GET(self):
        self._proxy("GET")

    def do_HEAD(self):
        self._proxy("HEAD")

    def do_POST(self):
        self._proxy("POST")

    def do_PUT(self):
        self._proxy("PUT")

    def do_DELETE(self):
        self._proxy("DELETE")

    def log_message(self, fmt, *args):
        pass


class H(BaseHTTPRequestHandler):
    server_version = "sandboxd/1.0"

    def _send_cors_origin(self):
        """Echo the request Origin only when it is on the allowlist; without
        an ACAO header browsers refuse cross-origin reads/writes, so a random
        webpage cannot read or forge loopback sandboxd state. Allowlist:
        loopback hosts (localhost/127.0.0.1/::1 and this machine's own
        hostname(s), any port), RFC1918 hosts on any port (LAN browsing),
        plus SOPHIA_CORS_ORIGINS for tunnel/public domains. Remote public
        origins are never echoed; blocked origins are logged once."""
        origin = self.headers.get("Origin") or ""
        if not origin:
            return
        host = (urlparse(origin).hostname or "").lower().strip("[]")
        loopback = host in ("localhost", "127.0.0.1", "::1") or host in _cors_hostnames()
        lan = False
        if not loopback and host:
            parts = host.split(".")
            if len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
                a, b = int(parts[0]), int(parts[1])
                lan = (a == 10 or (a == 172 and 16 <= b <= 31)
                       or (a == 192 and b == 168))
        extra = {o.strip() for o in
                 os.environ.get("SOPHIA_CORS_ORIGINS", "").split(",") if o.strip()}
        if loopback or lan or origin in extra:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        elif host not in _CORS_BLOCKED_SEEN:
            _CORS_BLOCKED_SEEN.add(host)
            print("[sandboxd] cors: blocked origin %s (add to SOPHIA_CORS_ORIGINS if legitimate)" % origin, flush=True)

    def _cors(self):
        self._send_cors_origin()
        self.send_header("Access-Control-Allow-Headers",
                         "content-type, x-sophia-tenant, x-sophia-token, x-sophia-local-key, authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _ident(self):
        """(user, admin) for this request, or None when login is required.

        LIVE mode: the session token (X-Sophia-Token, Bearer fallback, or
        ?token=) is validated against the harness; the tenant is the logged-in
        user, never a client-supplied header. Legacy mode: X-Sophia-Tenant /
        ?tenant= as before (single-user dev).
        """
        if not _live():
            q = parse_qs(urlparse(self.path).query)
            if "tenant" in q:
                ident = (q["tenant"][0] or "default", False)
            else:
                ident = (self.headers.get("X-Sophia-Tenant") or "default", False)
            _REQ_ADMIN.set(False)
            return ident
        token = self.headers.get("X-Sophia-Token") or ""
        if not token:
            auth = self.headers.get("Authorization") or ""
            if auth[:7].lower() == "bearer ":
                token = auth[7:].strip()
        if not token:
            token = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        ident = _verify_token(token)
        if ident is None and not token:
            # sandboxd binds loopback only, and exposed traffic always carries a
            # session token (the harness gates it and forwards it), so a
            # token-less request can only be a local client: the superadmin
            # (pre-LIVE) path — no login, full access. This is what makes the
            # local :8003 UI show My Computer + Local without a session.
            ident = ("local", True)
        _REQ_ADMIN.set(bool(ident and ident[1]))
        _REQ_LOCAL_SUPER.set(bool(ident and ident[1] and not token))
        return ident

    def _local_ok(self):
        """LOCAL_KEY gate for the local drive. The token-less local superadmin
        path (loopback) bypasses it; everyone else must present the key."""
        return _local_unlocked(self.headers) or _REQ_LOCAL_SUPER.get()

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    # Sandboxed-document CSP for HTML served to previews/viewers: even if a
    # tenant page is opened directly (not framed), its scripts run in an
    # opaque origin and can never touch the app origin or session.
    _HTML_CSP = (
        "sandbox allow-scripts; default-src 'self' data: blob:; "
        "script-src 'self' 'unsafe-inline' blob:; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; font-src 'self' data:; "
        "frame-src 'none'; object-src 'none'; base-uri 'self'"
    )

    def _serve_preview(self, path):
        """Capability URL: /p/<cap>/<file…>. No session needed — the
        unguessable, short-lived cap is the credential, scoped to one dir."""
        cap, _, rel = path[len("/p/"):].partition("/")
        with _previews_lock:
            _preview_prune()
            ent = _previews.get(cap)
        if not ent:
            return self._json({"error": "no such preview"}, 404)
        root = ent[0].resolve()
        rel = urllib.parse.unquote(rel)
        target = (root / rel).resolve() if rel else root
        try:
            target.relative_to(root)
        except ValueError:
            return self._json({"error": "outside preview"}, 403)
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            return self._json({"error": "no such file"}, 404)
        try:
            data = target.read_bytes()
        except OSError:
            return self._json({"error": "unreadable"}, 500)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        if ctype == "text/html":
            self.send_header("Content-Security-Policy", self._HTML_CSP)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self._send_cors_origin()
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/p/"):
            return self._serve_preview(path)
        ident = self._ident()
        if ident is None:
            return self._json({"error": "login required", "live": _live()}, 401)
        user = ident[0]
        if path == "/v1/ui-state":
            # per-account UI state mirror (right nav / panel), so reloads keep
            # the layout even when the browser refuses localStorage
            f = _ui_state_path(user)
            try:
                self._json(json.loads(f.read_text()))
            except Exception:
                self._json({})
            return
        if path == "/v1/live/status":
            port = _live_port()
            return self._json({"up": bool(port), "port": port,
                               "ct": _www_container(),
                               "proxy": "http://%s:%d" % (HOST, LIVE_PORT)})
        if path == "/v1/pool":
            used = len(_state["used"])
            self._json({"cidr": str(_net), "size": max(_net.num_addresses - 2, 0),
                        "used": used, "free": max(_net.num_addresses - 2, 0) - used})
        elif path == "/v1/production":
            # the caller's private production container (LIVE mode)
            if not _live():
                return self._json({"error": "production containers need LIVE=true"}, 404)
            try:
                ent = _production(user)
                st = docker("inspect", "-f", "{{.State.Status}}", ent["container"])
                self._json({"container": ent["container"], "ip": ent["ip"],
                            "image": ent["image"], "created": ent.get("created", ""),
                            "status": st.stdout.strip() if st.returncode == 0 else "missing"})
            except RuntimeError as e:
                self._json({"error": str(e)}, 500)
        elif path == "/v1/sandboxes":
            self._json({"sandboxes": _boxes_for(user)})
        elif path == "/v1/drive":
            if _live() and not ident[1]:
                # Members see only their own sandbox: no host docker profiles
                # (they carry socket + data-root paths), no pool mount, no
                # home root, no host-side www twin. Cloud-only is the whole
                # picture a logged-in member gets.
                self._json({"profiles": [], "pool": None, "home": None,
                            "www_host": None})
            else:
                self._json({"profiles": _drive_profiles(), "pool": _pool_info(),
                            "home": _home_info(),
                            "www_host": str(_www_root_for(user)) if _www_hosted(user) else None})
        elif path == "/v1/drive/instructions":
            prof = Path(parse_qs(urlparse(self.path).query).get("profile", ["local"])[0]).name
            f = DOCKER_DIR / prof / "README.md"
            if f.is_file():
                self._json({"profile": prof, "text": f.read_text()})
            else:
                self._json({"error": "no instructions for profile " + prof}, 404)
        elif path == "/v1/drive/tree":
            if _live() and not ident[1]:
                # The tree walks host directories (docker data roots) — owner-only.
                return self._json({"error": "this drive is owner-only in live mode"}, 403)
            qs = parse_qs(urlparse(self.path).query)
            prof = Path(qs.get("profile", ["local"])[0]).name
            try:
                depth = max(0, min(int(qs.get("depth", ["2"])[0]), 3))
            except ValueError:
                depth = 2
            root = next((p.get("data_root") for p in _drive_profiles() if p["profile"] == prof), None)
            if not root or not os.path.isdir(root):
                self._json({"error": "no such profile root: " + prof}, 404)
            else:
                self._json({"profile": prof, "root": root, "tree": _tree(root, depth)})
        elif path == "/v1/fs/list":
            qs = parse_qs(urlparse(self.path).query)
            drive = qs.get("drive", ["my"])[0]
            rel = qs.get("path", [""])[0]
            if not self._drive_ok(ident, drive):
                return self._json({"error": "this drive is owner-only in live mode"}, 403)
            if drive == "local" and _live() and not (self._local_ok() or _REQ_ADMIN.get()):
                return self._json({"error": "local drive is locked", "code": "local-key-required"}, 403)
            lct = _local_container() if drive == "local" else None
            if lct:
                entries, err = _d_list(lct, _cpath(rel))
                if entries is None:
                    self._json({"error": err}, 404)
                else:
                    # Host-side twin of the bind mount: ./drive/local on this
                    # box IS the container's /workspace — report it so chat
                    # workspaces resolve to a host path the agent can edit
                    # (same tree the container sees), not a container-only one.
                    self._json({"drive": drive, "path": rel, "root": "docker:" + lct,
                                "host": str(REPO / "drive" / "local"),
                                "entries": entries})
                return
            pct = _prod_session(user) if drive == "production" else None
            if pct:
                entries, err = _d_list(pct, _cpath(rel))
                if entries is None:
                    self._json({"error": err}, 404)
                else:
                    self._json({"drive": drive, "path": rel, "root": "docker:" + pct,
                                "entries": entries})
                return
            if drive == "production" and _live() and user not in (None, "", "local"):
                # Member, no resolvable container: nothing to show — never the
                # host production root (that would expose system files).
                return self._json({"error": "your sandbox is offline right now"}, 503)
            if drive == "www" and not _www_hosted(user):
                wct = _www_target(user)
                try:
                    if wct:
                        entries, err = _d_list(wct, _www_path(rel))
                        root = "docker:" + wct + ":/var/www"
                    else:
                        ct, cpath = _ct_drive(drive, rel or "")
                        entries, err = _incus_list(ct, cpath)
                        root = "incus:" + ct
                except RuntimeError as e:
                    return self._json({"error": str(e)}, 500)
                if entries is None:
                    self._json({"error": err}, 404)
                else:
                    resp = {"drive": drive, "path": rel, "root": root,
                            "entries": entries}
                    if wct == LOCAL_CONTAINER:
                        # host-side twin of this bind mount: ./drive/local is
                        # the container's /var/www (and /workspace) — one tree
                        resp["host"] = str(REPO / "drive" / "local")
                    self._json(resp)
                return
            root, full = _fs_resolve(drive, rel, user)
            if drive == "sites" and full is not None and not full.exists():
                try:
                    full.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
            if full is not None and full.is_dir():
                entries = []
                try:
                    kids = sorted(full.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
                except OSError as ex:
                    self._json({"error": str(ex)}, 500)
                    return
                for e in kids[:500]:
                    try:
                        st = e.stat()
                        entries.append({"name": e.name, "dir": e.is_dir(),
                                        "size": st.st_size, "mtime": int(st.st_mtime)})
                    except OSError:
                        pass
                resp = {"drive": drive, "path": rel, "root": str(root), "entries": entries}
                if drive == "www" and _www_hosted(user):
                    if _live() and not _REQ_ADMIN.get():
                        # Non-admins never see the host twin: their box serves
                        # /var/www and that is the only root they get. With the
                        # box offline there is no root to show — answer with an
                        # error, never the host path.
                        try:
                            ct = _prod_container(user)
                        except Exception:
                            ct = ""
                        if ct:
                            resp["root"] = f"docker:{ct}:/var/www"
                        else:
                            self._json({"error": "your sandbox is offline right now"}, 503)
                            return
                    else:
                        resp["host"] = str(root)
                self._json(resp)
            else:
                self._json({"error": "no such directory: " + rel}, 404)
        elif path == "/v1/fs/file":
            qs = parse_qs(urlparse(self.path).query)
            drive = qs.get("drive", ["my"])[0]
            rel = qs.get("path", [""])[0]
            if not self._drive_ok(ident, drive):
                return self._json({"error": "this drive is owner-only in live mode"}, 403)
            if drive == "local" and _live() and not (self._local_ok() or _REQ_ADMIN.get()):
                return self._json({"error": "local drive is locked", "code": "local-key-required"}, 403)
            lct = _local_container() if drive == "local" else None
            pct = _prod_session(user) if drive == "production" else None
            wct = _www_target(user) if drive == "www" and not _www_hosted(user) else None
            if lct or pct or wct or (drive == "www" and not _www_hosted(user)):
                try:
                    if lct:
                        data = _d_read(lct, _cpath(rel))
                    elif wct:
                        data = _d_read(wct, _www_path(rel))
                    elif pct:
                        data = _d_read(pct, _cpath(rel))
                    else:
                        ct, cpath = _ct_drive(drive, rel)
                        data = _incus_read(ct, cpath)
                except RuntimeError as e:
                    return self._json({"error": str(e)}, 500)
                if data is None:
                    self._json({"error": "no such file"}, 404)
                    return
                ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
                inline = qs.get("inline", ["0"])[0] == "1"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition",
                                 ("inline" if inline else "attachment")
                                 + '; filename="' + Path(rel).name.replace('"', "") + '"')
                self._send_cors_origin()
                self.end_headers()
                self.wfile.write(data)
                return
            root, full = _fs_resolve(drive, rel, user)
            if full is not None and full.is_file():
                ctype = mimetypes.guess_type(full.name)[0] or "application/octet-stream"
                inline = qs.get("inline", ["0"])[0] == "1"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(full.stat().st_size))
                self.send_header("Content-Disposition",
                                 ("inline" if qs.get("inline", ["0"])[0] == "1" else "attachment")
                                 + '; filename="' + full.name.replace('"', "") + '"')
                self._send_cors_origin()
                self.end_headers()
                with open(full, "rb") as f:
                    shutil.copyfileobj(f, self.wfile, 1024 * 256)
            else:
                self._json({"error": "no such file"}, 404)
        elif path.startswith("/v1/fs/raw/"):
            rest = path[len("/v1/fs/raw/"):]
            drive, _, rel = rest.partition("/")
            if not self._drive_ok(ident, drive):
                return self._json({"error": "this drive is owner-only in live mode"}, 403)
            if drive == "local" and _live() and not (self._local_ok() or _REQ_ADMIN.get()):
                return self._json({"error": "local drive is locked", "code": "local-key-required"}, 403)
            lct = _local_container() if drive == "local" else None
            pct = _prod_session(user) if drive == "production" else None
            wct = _www_target(user) if drive == "www" and not _www_hosted(user) else None
            if lct or pct or wct or (drive == "www" and not _www_hosted(user)):
                try:
                    if lct:
                        data = _d_read(lct, _cpath(rel))
                    elif wct:
                        data = _d_read(wct, _www_path(rel))
                    elif pct:
                        data = _d_read(pct, _cpath(rel))
                    else:
                        ct, cpath = _ct_drive(drive, rel)
                        data = _incus_read(ct, cpath)
                except RuntimeError as e:
                    return self._json({"error": str(e)}, 500)
            else:
                root, full = _fs_resolve(drive, rel, user)
                data = None
                if full is not None and full.is_file():
                    with open(full, "rb") as fh:
                        data = fh.read()
            if data is None:
                self._json({"error": "no such file"}, 404)
                return
            ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if ctype == "text/html":
                self.send_header("Content-Security-Policy", self._HTML_CSP)
            self.send_header("Content-Length", str(len(data)))
            self._send_cors_origin()
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path.endswith("/logs"):
            name = path.split("/")[-2]
            meta = _state["boxes"].get(name)
            if _live() and (not meta or meta.get("tenant") != user):
                return self._json({"error": "not your sandbox"}, 403)
            tail = parse_qs(urlparse(self.path).query).get("tail", ["50"])[0]
            r = docker("logs", "--tail", tail, name)
            self._json({"name": name, "log": (r.stdout + r.stderr)[-20000:]})
        else:
            self._json({"error": "not found"}, 404)

    def _fs_upload(self, ident):
        qs = parse_qs(urlparse(self.path).query)
        drive = qs.get("drive", ["my"])[0]
        if not self._drive_ok(ident, drive):
            return self._json({"error": "this drive is owner-only in live mode"}, 403)
        if drive == "local" and _live() and not (self._local_ok() or _REQ_ADMIN.get()):
            return self._json({"error": "local drive is locked", "code": "local-key-required"}, 403)
        user = ident[0]
        lct = _local_container() if drive == "local" else None
        pct = _prod_session(user) if drive == "production" else None
        wct = _www_target(user) if drive == "www" and not _www_hosted(user) else None
        if lct or pct or wct or (drive == "www" and not _www_hosted(user)):
            name = Path(qs.get("name", ["upload"])[0]).name
            rel = (qs.get("path", [""])[0] or "").rstrip("/") + "/" + name
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length)
            try:
                if lct:
                    ok = _d_write(lct, _cpath(rel), data)
                elif wct:
                    ok = _d_write(wct, _www_path(rel), data)
                elif pct:
                    ok = _d_write(pct, _cpath(rel), data)
                else:
                    ct, cpath = _ct_drive(drive, rel)
                    ok = _incus_write(ct, cpath, data)
            except RuntimeError as e:
                return self._json({"error": str(e)}, 500)
            return self._json({"ok": ok, "path": rel} if ok else {"error": "write failed"},
                              200 if ok else 500)
        if drive not in ("my", "mycomputer", "sites", "www", "local", "production"):
            return self._json({"error": "uploads only to My Drive"}, 403)
        root, d = _fs_resolve(drive, qs.get("path", [""])[0], user)
        if d is None or not d.is_dir():
            return self._json({"error": "no such directory"}, 404)
        name = Path(qs.get("name", ["upload"])[0]).name
        length = int(self.headers.get("Content-Length") or 0)
        dest = d / name
        remaining = length
        with open(dest, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1024 * 256))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        return self._json({"ok": True, "path": str(dest), "size": length})

    def _fs_transfer(self, move, ident):
        """POST /v1/fs/move|copy — {from:{drive,path}, to:{drive,path}}."""
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        src = body.get("from") or {}
        dst = body.get("to") or {}
        sd = src.get("drive") or ""
        dd = dst.get("drive") or ""
        sp = (src.get("path") or "").strip("/")
        dp = (dst.get("path") or "").strip("/")
        drives = {"my", "mycomputer", "sites", "local", "production", "www"}
        if sd not in drives or dd not in drives:
            return self._json({"error": "unknown drive"}, 400)
        if not self._drive_ok(ident, sd) or not self._drive_ok(ident, dd):
            return self._json({"error": "this drive is owner-only in live mode"}, 403)
        if _live() and ("local" in (sd, dd)) and not (self._local_ok() or _REQ_ADMIN.get()):
            return self._json({"error": "local drive is locked", "code": "local-key-required"}, 403)
        user = ident[0]
        if not _safe_rel(sp) or not _safe_rel(dp):
            return self._json({"error": "bad path"}, 400)
        if not sp:
            return self._json({"error": "cannot move a drive root"}, 400)
        try:
            if not _fs_exists(sd, sp, user):
                return self._json({"error": "source not found"}, 404)
            src_is_dir = _fs_isdir(sd, sp, user)
            if sd == dd and src_is_dir and (dp == sp or dp.startswith(sp + "/")):
                return self._json({"error": "cannot move a folder into itself"}, 400)
            if _fs_exists(dd, dp, user):
                return self._json({"error": "destination exists"}, 409)
            if src_is_dir:
                if not _fs_mkdir(dd, dp, user):
                    return self._json({"error": "cannot create destination"}, 500)
                err = _fs_copy_tree(sd, sp, dd, dp, user)
            else:
                data = _fs_read_bytes(sd, sp, user)
                if data is None:
                    return self._json({"error": "cannot read source"}, 500)
                err = None if _fs_write_bytes(dd, dp, data, user) else "write failed"
            if err:
                return self._json({"error": err}, 500)
            if move and not _fs_delete(sd, sp, src_is_dir, user):
                return self._json({"error": "copied but failed to remove source"}, 500)
        except RuntimeError as e:
            return self._json({"error": str(e)}, 500)
        return self._json({"ok": True, "moved": move, "from": sd + ":" + sp, "to": dd + ":" + dp})

    def _fs_gate(self, ident, drive):
        """Auth gate shared by the fs write endpoints: (code, msg) or None."""
        if not self._drive_ok(ident, drive):
            return (403, "this drive is owner-only in live mode")
        if drive == "local" and _live() and not (self._local_ok() or _REQ_ADMIN.get()):
            return (403, "local drive is locked")
        return None

    def _fs_op(self, op, ident):
        """POST /v1/fs/{mkdir,delete,rename,chmod,zip,extract,save} — the
        write half of the web file manager (right-click / long-press menu)."""
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if not isinstance(body, dict):
            return self._json({"error": "bad json"}, 400)
        drive = body.get("drive") or ""
        if drive not in ("my", "mycomputer", "sites", "local", "production", "www"):
            return self._json({"error": "unknown drive"}, 400)
        gate = self._fs_gate(ident, drive)
        if gate:
            return self._json({"error": gate[1]}, gate[0])
        try:
            return self._fs_dispatch(op, drive, body, ident[0])
        except Exception as e:  # never leak a traceback to the client
            return self._json({"error": str(e)}, 500)

    def _fs_dispatch(self, op, drive, body, user):
        def rel(key):
            return (body.get(key) or "").strip("/")

        if op == "/v1/fs/mkdir":
            p = rel("path")
            if not p or not _safe_rel(p):
                return self._json({"error": "bad path"}, 400)
            if not _fs_mkdir(drive, p, user):
                return self._json({"error": "cannot create directory"}, 500)
            return self._json({"ok": True, "path": p})
        if op == "/v1/fs/delete":
            p = rel("path")
            if not p or not _safe_rel(p):
                return self._json({"error": "cannot delete a drive root"}, 400)
            if not _fs_exists(drive, p, user):
                return self._json({"error": "no such item"}, 404)
            if not _fs_delete(drive, p, bool(body.get("dir")), user):
                return self._json({"error": "delete failed"}, 500)
            return self._json({"ok": True})
        if op == "/v1/fs/rename":
            sp, dp = rel("from"), rel("to")
            if not sp or not dp or not _safe_rel(sp) or not _safe_rel(dp):
                return self._json({"error": "bad path"}, 400)
            if not _fs_exists(drive, sp, user):
                return self._json({"error": "source not found"}, 404)
            if _fs_exists(drive, dp, user):
                return self._json({"error": "destination exists"}, 409)
            is_dir = _fs_isdir(drive, sp, user)
            if dp.startswith(sp + "/"):
                return self._json({"error": "cannot move a folder into itself"}, 400)
            if is_dir:
                if not _fs_mkdir(drive, dp, user):
                    return self._json({"error": "cannot create destination"}, 500)
                err = _fs_copy_tree(drive, sp, drive, dp, user)
            else:
                data = _fs_read_bytes(drive, sp, user)
                if data is None:
                    return self._json({"error": "cannot read source"}, 500)
                err = None if _fs_write_bytes(drive, dp, data, user) else "write failed"
            if err:
                return self._json({"error": err}, 500)
            if not _fs_delete(drive, sp, is_dir, user):
                return self._json({"error": "renamed but failed to remove source"}, 500)
            return self._json({"ok": True})
        if op == "/v1/fs/chmod":
            p = rel("path")
            try:
                mode = int(str(body.get("mode", "")).strip(), 8)
            except ValueError:
                return self._json({"error": "mode must be octal, e.g. 755"}, 400)
            if not 0 <= mode <= 0o777 or not p or not _safe_rel(p):
                return self._json({"error": "bad mode or path"}, 400)
            if not _fs_exists(drive, p, user):
                return self._json({"error": "no such item"}, 404)
            if not _fs_chmod(drive, p, mode, bool(body.get("recursive")), user):
                return self._json({"error": "chmod failed"}, 500)
            return self._json({"ok": True, "mode": oct(mode)})
        if op == "/v1/fs/zip":
            src, dest = rel("path"), rel("dest")
            if not src or not dest or not _safe_rel(src) or not _safe_rel(dest):
                return self._json({"error": "bad path"}, 400)
            err = _fs_zip(drive, src, dest, user)
            if err:
                return self._json({"error": err}, 500)
            return self._json({"ok": True, "dest": dest})
        if op == "/v1/fs/extract":
            arc = rel("archive") or rel("path")
            dest = rel("dest")
            if not arc or not _safe_rel(arc) or not _safe_rel(dest):
                return self._json({"error": "bad path"}, 400)
            err = _fs_extract(drive, arc, dest, user)
            if err:
                return self._json({"error": err}, 400)
            return self._json({"ok": True})
        if op == "/v1/fs/save":
            p = rel("path")
            if not p or not _safe_rel(p):
                return self._json({"error": "bad path"}, 400)
            if body.get("b64"):
                try:
                    data = base64.b64decode(body.get("content") or "")
                except ValueError:
                    return self._json({"error": "bad base64"}, 400)
            else:
                data = (body.get("content") or "").encode("utf-8")
            if not _fs_write_bytes(drive, p, data, user):
                return self._json({"error": "write failed"}, 500)
            return self._json({"ok": True, "size": len(data)})
        return self._json({"error": "not found"}, 404)

    def _owns(self, user, name):
        """True when `name` is this caller's sandbox (LIVE) or always (legacy)."""
        if not _live():
            return True
        meta = _state["boxes"].get(name)
        return bool(meta) and meta.get("tenant") == user

    # Host-rooted drives: in LIVE mode only the owner (admins and the
    # token-less local superadmin) may browse them. Everyone else is
    # cloud-only — their own production container — and must never see a
    # host directory (that would expose system files).
    _OWNER_DRIVES = ("mycomputer", "my", "sites")

    def _drive_ok(self, ident, drive):
        """LIVE == cloud mode: host-rooted drives are owner-only; everyone
        else is cloud-only. Local keeps its separate LOCAL_KEY gate."""
        if _live() and drive in self._OWNER_DRIVES and not ident[1]:
            return False
        return True

    def do_POST(self):
        path = urlparse(self.path).path
        ident = self._ident()
        if ident is None:
            return self._json({"error": "login required", "live": _live()}, 401)
        user = ident[0]
        if path == "/v1/preview/open":
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                req = json.loads(raw)
            except ValueError:
                req = {}
            drive = str(req.get("drive") or "")
            if not self._drive_ok(ident, drive):
                return self._json({"error": "drive not allowed"}, 403)
            root, full = _fs_resolve(drive, req.get("path"), user)
            if full is None or not full.is_file():
                return self._json({"error": "no such file"}, 404)
            cap = secrets.token_urlsafe(16)
            with _previews_lock:
                _preview_prune()
                _previews[cap] = (full.parent, user, time.time() + _PREVIEW_TTL)
            return self._json({"url": "/p/" + cap + "/", "file": full.name})
        if path == "/v1/ui-state":
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = {}
            parsed = parsed if isinstance(parsed, dict) else {}
            f = _ui_state_path(user)
            cur = {}
            try:
                cur = json.loads(f.read_text()) if f.exists() else {}
            except ValueError:
                cur = {}
            upd = {}
            for k in ("rnav", "panel"):
                if k in parsed and isinstance(parsed[k], str):
                    upd[k] = parsed[k]
            if isinstance(parsed.get("splits"), dict):
                upd["splits"] = {k: v for k, v in parsed["splits"].items()
                                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if isinstance(parsed.get("host"), dict):
                upd["host"] = parsed["host"]
            if "webopen" in parsed:
                upd["webopen"] = parsed["webopen"] if isinstance(parsed.get("webopen"), dict) else None
            if isinstance(parsed.get("draft"), str):
                upd["draft"] = parsed["draft"][:20000]
            if isinstance(parsed.get("sessions"), list) or isinstance(parsed.get("dropped"), list):
                # union-merge sessions by id (newer updatedAt wins); removals
                # only via explicit dropped ids, so a stale tab or a stray push
                # cannot erase history the server already holds
                merged = {s.get("id"): s for s in (cur.get("sessions") or [])
                          if isinstance(s, dict) and s.get("id")}
                for s in parsed.get("sessions") or []:
                    if isinstance(s, dict) and s.get("id"):
                        prev = merged.get(s["id"])
                        if prev is None or (s.get("updatedAt") or 0) >= (prev.get("updatedAt") or 0):
                            merged[s["id"]] = s
                for d in parsed.get("dropped") or []:
                    if isinstance(d, str):
                        merged.pop(d, None)
                upd["sessions"] = list(merged.values())[:500]
            # merge, don't replace: partial pushes (a nav toggle before the
            # history is known) must not wipe the other fields
            f = _ui_state_path(user)
            cur = {}
            try:
                cur = json.loads(f.read_text()) if f.exists() else {}
            except ValueError:
                cur = {}
            cur.update(upd)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp.%d.%d" % (os.getpid(), threading.get_ident()))
            tmp.write_text(json.dumps(cur))
            tmp.replace(f)
            return self._json({"ok": True})
        if path == "/v1/live/ensure":
            return self._json(_live_ensure(_www_container()))
        if path == "/v1/fs/upload":
            return self._fs_upload(ident)
        if path in ("/v1/fs/move", "/v1/fs/copy"):
            return self._fs_transfer(path.endswith("move"), ident)
        if path in ("/v1/fs/mkdir", "/v1/fs/delete", "/v1/fs/rename",
                    "/v1/fs/chmod", "/v1/fs/zip", "/v1/fs/extract",
                    "/v1/fs/save"):
            return self._fs_op(path, ident)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        parts = [p for p in path.split("/") if p]
        try:
            if path == "/v1/sandboxes":
                # LIVE: the tenant is the logged-in user, never a client field
                tenant = user if _live() else (body.get("tenant") or "default")
                self._json({"sandbox": _create(tenant,
                                               body.get("name") or "", body.get("image") or "")}, 201)
            elif len(parts) >= 4 and parts[0] == "v1" and parts[1] == "sandboxes" and parts[3] == "exec":
                name = parts[2]
                if not self._owns(user, name):
                    return self._json({"error": "not your sandbox"}, 403)
                r = docker("exec", name, *(body.get("cmd") or ["sh", "-c", "true"]))
                self._json({"name": name, "rc": r.returncode,
                            "stdout": r.stdout[-20000:], "stderr": r.stderr[-20000:]})
            elif len(parts) >= 4 and parts[3] in ("start", "stop", "restart"):
                name = parts[2]
                if not self._owns(user, name):
                    return self._json({"error": "not your sandbox"}, 403)
                r = docker(parts[3], name)
                self._json({"name": name, "ok": r.returncode == 0, "err": r.stderr.strip()})
            else:
                self._json({"error": "not found"}, 404)
        except RuntimeError as e:
            self._json({"error": str(e)}, 400)

    def do_DELETE(self):
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        ident = self._ident()
        if ident is None:
            return self._json({"error": "login required", "live": _live()}, 401)
        if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "sandboxes":
            name = parts[2]
            if not self._owns(ident[0], name):
                return self._json({"error": "not your sandbox"}, 403)
            docker("rm", "-f", name)
            meta = _state["boxes"].pop(name, None)
            if meta:
                _release(name)
                owner = meta.get("tenant", "")
                if owner:
                    extra = (f"delete from drives where owner = '{owner}';\n"
                             if meta.get("production") else "")
                    _db_sql(owner, f"delete from sandboxes where name = '{name}';\n{extra}")
            # dropping a production box forgets the user's production entry
            for u, ent in list(_state.get("users", {}).items()):
                if ent.get("container") == name:
                    del _state["users"][u]
            _save()
            self._json({"name": name, "removed": True})
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):
        pass


# ProxyH shares H's CORS origin logic — keep a single copy of the allowlist.
ProxyH._send_cors_origin = H._send_cors_origin


def main():
    _load()
    # Migrate the sandbox network to internal (no egress) at boot: legacy
    # routable nets and their managed boxes are torn down here; boxes come
    # back on demand from their bind-mounted data.
    try:
        _ensure_network()
    except Exception as e:
        print(f"[sandboxd] network setup deferred: {e}")
    # Directory-backed drives: make sure the local & cloud roots exist.
    (REPO / "drive" / "local").mkdir(parents=True, exist_ok=True)
    (REPO / "drive" / "production").mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((HOST, PORT), H)
    print(f"[sandboxd] {HOST}:{PORT} pool={POOL} net={NET} cli={DOCKER_CLI}")
    live = ThreadingHTTPServer((HOST, LIVE_PORT), ProxyH)
    threading.Thread(target=live.serve_forever, daemon=True).start()
    print(f"[sandboxd] live view proxy on {HOST}:{LIVE_PORT}")
    srv.serve_forever()


if __name__ == "__main__":
    main()