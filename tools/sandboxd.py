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

Docker is driven through the portable rootless CLI (drive/docker/bin/docker);
override with DOCKER_CLI / DOCKER_HOST. State: drive/sandboxd/state.json.
Tenants are isolated by the X-Sophia-Tenant header (or ?tenant=), default
"default"; a tenant only ever sees/controls its own sandboxes.
"""
import ipaddress
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import threading
import time
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

REPO = Path(__file__).resolve().parent.parent
DOCKER_CLI = os.environ.get("DOCKER_CLI", str(REPO / "drive/docker/bin/docker"))
DOCKER_HOST = os.environ.get("DOCKER_HOST", f"unix://{REPO}/drive/docker/runtime/production/docker.sock")
DOCKER_DIR = REPO / "drive" / "docker"
POOL = os.environ.get("SANDBOX_POOL", "100.64.0.0/10")
NET = os.environ.get("SANDBOX_NET", "sophia-sandbox")
STATE_DIR = Path(os.environ.get("SANDBOX_STATE_DIR", str(REPO / "drive/sandboxd")))
HOST = os.environ.get("SANDBOX_HOST", "127.0.0.1")
PORT = int(os.environ.get("SANDBOX_PORT", "8091"))

_lock = threading.Lock()
_state = {"used": {}, "cursor": 1, "boxes": {}}  # used: idx -> name ; boxes: name -> meta


def _load():
    global _state
    p = STATE_DIR / "state.json"
    if p.is_file():
        try:
            d = json.loads(p.read_text())
            _state = {"used": {int(k): v for k, v in d.get("used", {}).items()},
                      "cursor": int(d.get("cursor", 1)),
                      "boxes": d.get("boxes", {})}
        except Exception:
            pass


def _save():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "state.json").write_text(json.dumps(_state, indent=1))


def docker(*args, **kw):
    env = dict(os.environ, DOCKER_HOST=DOCKER_HOST)
    return subprocess.run([os.environ.get("DOCKER_CLI", str(REPO / "drive/docker/bin/docker")), *args],
                          capture_output=True, text=True, timeout=kw.pop("timeout", 60), env=env, **kw)


_net = ipaddress.ip_network(POOL, strict=False)


def _ensure_network():
    if docker("network", "inspect", NET).returncode != 0:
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
               image, "sleep", "infinity")
    if r.returncode != 0:
        docker("rm", "-f", name)  # drop any half-created container
        _release(name)
        raise RuntimeError(r.stderr.strip() or "docker run failed")
    _state["boxes"][name] = {"ip": ip, "image": image, "tenant": tenant,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _save()
    return {"name": name, "ip": ip, "image": image, "status": "running"}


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


def _fs_resolve(drive, rel):
    roots = _fs_roots()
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


CT_DRIVES = ("local", "production", "www")


def _safe_rel(rel):
    return all(seg not in ("", "..") for seg in rel.split("/")) if rel else True


def _fs_list(drive, rel):
    """[(name, is_dir, size)] or None when unreadable."""
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return None
        ct, cpath = _ct_drive(drive, rel)
        entries, err = _incus_list(ct, cpath)
        return None if err else [(e["name"], e["dir"], e["size"]) for e in entries]
    root, full = _fs_resolve(drive, rel or "")
    if full is None or not full.is_dir():
        return None
    out = []
    for p in sorted(full.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        out.append((p.name, p.is_dir(), p.stat().st_size if p.is_file() else 0))
    return out


def _fs_isdir(drive, rel):
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return False
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'test -d "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel)
    return full is not None and full.is_dir()


def _fs_exists(drive, rel):
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return False
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'test -e "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel)
    return full is not None and full.exists()


def _fs_read_bytes(drive, rel):
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return None
        ct, cpath = _ct_drive(drive, rel)
        return _incus_read(ct, cpath)
    root, full = _fs_resolve(drive, rel)
    if full is None or not full.is_file():
        return None
    return full.read_bytes()


def _fs_write_bytes(drive, rel, data):
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return False
        ct, cpath = _ct_drive(drive, rel)
        return _incus_write(ct, cpath, data)
    root, full = _fs_resolve(drive, rel)
    if full is None:
        return False
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(data)
    return True


def _fs_mkdir(drive, rel):
    if not rel:
        return True
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return False
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "mkdir", "-p", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel)
    if full is None:
        return False
    full.mkdir(parents=True, exist_ok=True)
    return True


def _fs_delete(drive, rel, is_dir):
    if drive in CT_DRIVES:
        if not _safe_rel(rel):
            return False
        ct, cpath = _ct_drive(drive, rel)
        r = _incus(["exec", ct, "--", "sh", "-c", 'rm -rf -- "$1"', "_", cpath])
        return r.returncode == 0
    root, full = _fs_resolve(drive, rel)
    if full is None:
        return False
    if is_dir:
        shutil.rmtree(full, ignore_errors=True)
    elif full.exists():
        full.unlink()
    return True


def _fs_copy_tree(sd, sp, dd, dp):
    """Recursively copy sp into dd/dp. Returns an error string or None."""
    entries = _fs_list(sd, sp)
    if entries is None:
        return "source unreadable: " + sd + ":" + (sp or "/")
    for name, is_dir, _size in entries:
        srel = sp + "/" + name if sp else name
        drel = dp + "/" + name if dp else name
        if is_dir:
            if not _fs_mkdir(dd, drel):
                return "cannot create directory: " + drel
            err = _fs_copy_tree(sd, srel, dd, drel)
            if err:
                return err
        else:
            data = _fs_read_bytes(sd, srel)
            if data is None:
                return "cannot read: " + srel
            if not _fs_write_bytes(dd, drel, data):
                return "cannot write: " + drel
    return None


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
    def _proxy(self, method):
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
        self.send_header("Access-Control-Allow-Origin", "*")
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
        self.send_header("Access-Control-Allow-Origin", "*")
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

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "content-type, x-sophia-tenant")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _tenant(self):
        q = parse_qs(urlparse(self.path).query)
        if "tenant" in q:
            return q["tenant"][0] or "default"
        return self.headers.get("X-Sophia-Tenant") or "default"

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/v1/live/status":
            port = _live_port()
            return self._json({"up": bool(port), "port": port,
                               "ct": _www_container(),
                               "proxy": "http://%s:%d" % (HOST, LIVE_PORT)})
        if path == "/v1/pool":
            used = len(_state["used"])
            self._json({"cidr": str(_net), "size": max(_net.num_addresses - 2, 0),
                        "used": used, "free": max(_net.num_addresses - 2, 0) - used})
        elif path == "/v1/sandboxes":
            self._json({"sandboxes": _boxes_for(self._tenant())})
        elif path == "/v1/drive":
            self._json({"profiles": _drive_profiles(), "pool": _pool_info(),
                        "home": _home_info()})
        elif path == "/v1/drive/instructions":
            prof = Path(parse_qs(urlparse(self.path).query).get("profile", ["local"])[0]).name
            f = DOCKER_DIR / prof / "README.md"
            if f.is_file():
                self._json({"profile": prof, "text": f.read_text()})
            else:
                self._json({"error": "no instructions for profile " + prof}, 404)
        elif path == "/v1/drive/tree":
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
            if drive in ("local", "production", "www"):
                ct, cpath = _ct_drive(drive, rel or "")
                entries, err = _incus_list(ct, cpath)
                if entries is None:
                    self._json({"error": err}, 404)
                else:
                    self._json({"drive": drive, "path": rel, "root": "incus:" + ct,
                                "entries": entries})
                return
            root, full = _fs_resolve(drive, rel)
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
                self._json({"drive": drive, "path": rel, "root": str(root), "entries": entries})
            else:
                self._json({"error": "no such directory: " + rel}, 404)
        elif path == "/v1/fs/file":
            qs = parse_qs(urlparse(self.path).query)
            drive = qs.get("drive", ["my"])[0]
            rel = qs.get("path", [""])[0]
            if drive in ("local", "production", "www"):
                ct, cpath = _ct_drive(drive, rel)
                data = _incus_read(ct, cpath)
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
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(data)
                return
            root, full = _fs_resolve(drive, rel)
            if full is not None and full.is_file():
                ctype = mimetypes.guess_type(full.name)[0] or "application/octet-stream"
                inline = qs.get("inline", ["0"])[0] == "1"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(full.stat().st_size))
                self.send_header("Content-Disposition",
                                 ("inline" if qs.get("inline", ["0"])[0] == "1" else "attachment")
                                 + '; filename="' + full.name.replace('"', "") + '"')
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                with open(full, "rb") as f:
                    shutil.copyfileobj(f, self.wfile, 1024 * 256)
            else:
                self._json({"error": "no such file"}, 404)
        elif path.startswith("/v1/fs/raw/"):
            rest = path[len("/v1/fs/raw/"):]
            drive, _, rel = rest.partition("/")
            if drive in ("local", "production", "www"):
                ct, cpath = _ct_drive(drive, rel)
                data = _incus_read(ct, cpath)
            else:
                root, full = _fs_resolve(drive, rel)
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
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path.endswith("/logs"):
            name = path.split("/")[-2]
            tail = parse_qs(urlparse(self.path).query).get("tail", ["50"])[0]
            r = docker("logs", "--tail", tail, name)
            self._json({"name": name, "log": (r.stdout + r.stderr)[-20000:]})
        else:
            self._json({"error": "not found"}, 404)

    def _fs_upload(self):
        qs = parse_qs(urlparse(self.path).query)
        drive = qs.get("drive", ["my"])[0]
        if drive in ("local", "production", "www"):
            name = Path(qs.get("name", ["upload"])[0]).name
            rel = (qs.get("path", [""])[0] or "").rstrip("/") + "/" + name
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length)
            ct, cpath = _ct_drive(drive, rel)
            ok = _incus_write(ct, cpath, data)
            return self._json({"ok": ok, "path": rel} if ok else {"error": "write failed"},
                              200 if ok else 500)
        if drive not in ("my", "mycomputer", "sites", "www"):
            return self._json({"error": "uploads only to My Drive"}, 403)
        root, d = _fs_resolve(drive, qs.get("path", [""])[0])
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

    def _fs_transfer(self, move):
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
        if not _safe_rel(sp) or not _safe_rel(dp):
            return self._json({"error": "bad path"}, 400)
        if not sp:
            return self._json({"error": "cannot move a drive root"}, 400)
        if not _fs_exists(sd, sp):
            return self._json({"error": "source not found"}, 404)
        src_is_dir = _fs_isdir(sd, sp)
        if sd == dd and src_is_dir and (dp == sp or dp.startswith(sp + "/")):
            return self._json({"error": "cannot move a folder into itself"}, 400)
        if _fs_exists(dd, dp):
            return self._json({"error": "destination exists"}, 409)
        if src_is_dir:
            if not _fs_mkdir(dd, dp):
                return self._json({"error": "cannot create destination"}, 500)
            err = _fs_copy_tree(sd, sp, dd, dp)
        else:
            data = _fs_read_bytes(sd, sp)
            if data is None:
                return self._json({"error": "cannot read source"}, 500)
            err = None if _fs_write_bytes(dd, dp, data) else "write failed"
        if err:
            return self._json({"error": err}, 500)
        if move and not _fs_delete(sd, sp, src_is_dir):
            return self._json({"error": "copied but failed to remove source"}, 500)
        return self._json({"ok": True, "moved": move, "from": sd + ":" + sp, "to": dd + ":" + dp})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/v1/live/ensure":
            return self._json(_live_ensure(_www_container()))
        if path == "/v1/fs/upload":
            return self._fs_upload()
        if path in ("/v1/fs/move", "/v1/fs/copy"):
            return self._fs_transfer(path.endswith("move"))
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        parts = [p for p in path.split("/") if p]
        try:
            if path == "/v1/sandboxes":
                self._json({"sandbox": _create(body.get("tenant") or self._tenant(),
                                               body.get("name") or "", body.get("image") or "")}, 201)
            elif len(parts) >= 4 and parts[0] == "v1" and parts[1] == "sandboxes" and parts[3] == "exec":
                name = parts[2]
                r = docker("exec", name, *(body.get("cmd") or ["sh", "-c", "true"]))
                self._json({"name": name, "rc": r.returncode,
                            "stdout": r.stdout[-20000:], "stderr": r.stderr[-20000:]})
            elif len(parts) >= 4 and parts[3] in ("start", "stop", "restart"):
                name = parts[2]
                r = docker(parts[3], name)
                self._json({"name": name, "ok": r.returncode == 0, "err": r.stderr.strip()})
            else:
                self._json({"error": "not found"}, 404)
        except RuntimeError as e:
            self._json({"error": str(e)}, 400)

    def do_DELETE(self):
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "sandboxes":
            name = parts[2]
            docker("rm", "-f", name)
            meta = _state["boxes"].pop(name, None)
            if meta:
                _release(name)
            _save()
            self._json({"name": name, "removed": True})
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):
        pass


def main():
    _load()
    srv = ThreadingHTTPServer((HOST, PORT), H)
    print(f"[sandboxd] {HOST}:{PORT} pool={POOL} net={NET} cli={DOCKER_CLI}")
    live = ThreadingHTTPServer((HOST, LIVE_PORT), ProxyH)
    threading.Thread(target=live.serve_forever, daemon=True).start()
    print(f"[sandboxd] live view proxy on {HOST}:{LIVE_PORT}")
    srv.serve_forever()


if __name__ == "__main__":
    main()