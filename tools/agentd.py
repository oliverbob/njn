#!/usr/bin/env python3
"""agentd — agent gateway for the sophia-njn stack.

Sits between the browser/CLI clients and the qwen4-engine llama-server:

  * serves the sophia web UI (web/index.html) on the public port
  * proxies ordinary OpenAI traffic (/v1/chat/completions, /v1/models, ...)
    to the backend llama-server
  * implements POST /v1/agent — the SSE agent loop the web UI and sophia-rs
    speak: task in, turn/delta/tool_call/tool_result/done events out. Tool
    calls are executed here, inside the workspace (file tools + bash). The
    `task` tool spawns a subagent (fresh context, own tool budget, depth
    cap) and reports its progress as sub_start/sub_delta/sub_turn/
    sub_tool_call/sub_tool_result/sub_done events tagged with the call id.

The protocol, tool set, system prompt and event names mirror the pattern in
~/repo/sophia (src/serve/agent.cpp + serve/http.cpp); budgets are scaled to
the engine's context window instead of the reference engine's 1M-token one.

Env:
  PORT / AGENTD_PORT      public port (default 8003)
  HOST / AGENTD_HOST      bind address (default 127.0.0.1)
  BACKEND_URL             llama-server base URL (default http://127.0.0.1:8081)
  UI_DIR                  dir with index.html (default <repo>/web)
  AGENT_WORKSPACE         default workspace root (default: repo root)
  AGENT_BASH              1/0, default 1
  AGENT_READ_ONLY         1/0, default 0 (plan mode)
  AGENT_MAX_TURNS         default 32
  AGENT_SUBAGENT_DEPTH    nested spawn levels allowed, default 2
  AGENT_SUBAGENT_TURNS    per-subagent turn cap, default 16
  AGENT_BASH_TIMEOUT      seconds, default 120
"""

import errno
import html as html_mod
import http.client
import json
import os
import platform
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# ── config ───────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent

HOST = os.environ.get("AGENTD_HOST") or os.environ.get("HOST_LOCAL") or "127.0.0.1"
PORT = int(os.environ.get("AGENTD_PORT") or os.environ.get("PORT") or "8003")
BACKEND_URL = (os.environ.get("BACKEND_URL") or "http://127.0.0.1:8081").rstrip("/")
BACKEND = urllib.parse.urlsplit(BACKEND_URL)
UI_DIR = Path(os.environ.get("UI_DIR") or str(REPO_ROOT / "web")).resolve()

# ── upstream override (web UI Models dialog) ────────────────────────────────
# When an upstream is applied in the UI, chat traffic (proxy + agent loop) goes
# there instead of BACKEND_URL. Persisted so the choice survives restarts;
# same JSON shape as sophia-harness's harness-upstream.json.
UPSTREAM_CFG_FILE = Path(os.environ.get("AGENTD_UPSTREAM_FILE")
                         or str(Path.home() / ".config" / "sophia" / "agentd-upstream.json"))
_upstream = {"base": "", "model": "", "key": ""}


def load_upstream_cfg():
    global _upstream
    try:
        data = json.loads(UPSTREAM_CFG_FILE.read_text())
    except Exception:
        return
    _upstream = {"base": str(data.get("upstream") or ""),
                 "model": str(data.get("model") or ""),
                 "key": str(data.get("key") or "")}


UPSTREAM_CFG_FILE = Path(os.environ.get("AGENTD_UPSTREAM_FILE")
                         or str(Path.home() / ".config" / "sophia" / "agentd-upstream.json"))
_upstream = {"base": "", "model": "", "key": ""}


def save_upstream_cfg():
    try:
        UPSTREAM_CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
        UPSTREAM_CFG_FILE.write_text(json.dumps(
            {"upstream": _upstream["base"], "model": _upstream["model"], "key": _upstream["key"]}))
    except Exception as e:
        log("could not persist upstream config: %s" % e)


def norm_upstream_base(base):
    """Normalize an OpenAI-style base URL so it always carries its /v1 suffix."""
    base = (base or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return ""
    if not base.endswith("/v1"):
        base += "/v1"
    return base


def active_backend():
    """SplitResult the chat traffic goes to: configured upstream if set."""
    if _upstream["base"]:
        try:
            return urllib.parse.urlsplit(_upstream["base"])
        except ValueError:
            pass
    return BACKEND


def backend_conn(timeout):
    sp = active_backend()
    if sp.scheme == "https":
        return http.client.HTTPSConnection(sp.hostname, sp.port or 443, timeout=timeout)
    return http.client.HTTPConnection(sp.hostname, sp.port or 80, timeout=timeout)


def upstream_path(path):
    """Map a client path onto the active backend (keeps /v1 prefixes aligned)."""
    sp = active_backend()
    bp = (sp.path or "").rstrip("/")
    if not bp or path.startswith(bp + "/") or path == bp:
        return path
    return bp + path


def own_hostnames():
    names = {"127.0.0.1", "localhost", "0.0.0.0", socket.gethostname()}
    try:
        names |= set(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return names

AGENT_WORKSPACE_DEFAULT = Path(os.environ.get("AGENT_WORKSPACE") or str(REPO_ROOT)).resolve()
AGENT_BASH = os.environ.get("AGENT_BASH", "1") not in ("0", "false", "no")
AGENT_READ_ONLY = os.environ.get("AGENT_READ_ONLY", "0") in ("1", "true", "yes")
AGENT_MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "32"))
AGENT_BASH_TIMEOUT = int(os.environ.get("AGENT_BASH_TIMEOUT", "120"))
# Subagents (the `task` tool): how deep nested spawns may go (opencode default: 2)
# and the per-subagent turn cap, clamped to the parent's remaining budget.
AGENT_SUBAGENT_DEPTH = int(os.environ.get("AGENT_SUBAGENT_DEPTH", "2"))
AGENT_SUBAGENT_TURNS = int(os.environ.get("AGENT_SUBAGENT_TURNS", "16"))
# The public port can be transiently held when the stack starts (the reference
# server's keepalive re-grabs it mid-load, a stale process lingers, ...). Retry
# the bind for this long instead of dying on the first EADDRINUSE; the launch
# script also watches for this process and relaunches it if it gives up.
AGENT_BIND_RETRY_SECS = int(os.environ.get("AGENT_BIND_RETRY_SECS", "90"))

# ── budgets (scaled for the engine's context window; sophia ran 1M tokens) ──

MAX_PATH_BYTES = 4096
MAX_READ_FILE_BYTES = 8 * 1024 * 1024
READ_OUTPUT_BYTES = 256 * 1024
MAX_WRITE_BYTES = 1024 * 1024
MAX_EDIT_STRING_BYTES = 512 * 1024
MAX_LIST_ENTRIES = 1000
BASH_OUTPUT_BYTES = 64 * 1024
READ_LINE_DEFAULT = 2000
READ_LINE_MAX = 5000

EVENT_OUTPUT_BYTES = 4 * 1024          # tool output echoed to the UI
TOOL_RESULT_BYTES = 6 * 1024           # per-result feed into the next prompt
TOTAL_TOOL_RESULT_BYTES = 24 * 1024    # cumulative feed budget per run
VERBATIM_TOOL_RESULTS = 3              # newest N tool results stay intact
HISTORY_MAX_CHARS = 12 * 1024          # prior-turn transcript carried in
AGENT_TIMEOUT_DEFAULT_S = 1800
AGENT_TIMEOUT_MAX_S = 7200
TOOL_STUB_PREFIX = "[elided tool output: "

WEB_TIMEOUT_S = 25
WEB_MAX_CHARS = 40 * 1024
WEB_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
             "Chrome/120.0.0.0 Safari/537.36")

# UI effort values -> Qwen4 template reasoning_effort ('xhigh','high','low','off')
EFFORT_MAP = {"none": "off", "minimal": "low", "low": "low",
              "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def log(msg):
    sys.stderr.write("[agentd] %s\n" % msg)
    sys.stderr.flush()


# ── backend helpers ──────────────────────────────────────────────────────────

_backend_model = None
_backend_ctx = 8192


def backend_request(method, path, body=None, timeout=30):
    """One-shot request to the backend; returns (status, bytes)."""
    conn = backend_conn(timeout)
    try:
        headers = {"Accept": "application/json"}
        if _upstream["key"]:
            headers["Authorization"] = "Bearer " + _upstream["key"]
        conn.request(method, upstream_path(path), body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def backend_model():
    global _backend_model
    if _upstream["model"]:
        return _upstream["model"]
    if _backend_model:
        return _backend_model
    try:
        status, data = backend_request("GET", "/v1/models")
        if status == 200:
            models = json.loads(data).get("data") or []
            if models:
                _backend_model = models[0].get("id") or "local-model"
    except Exception:
        pass
    _backend_model = _backend_model or "local-model"
    return _backend_model


# ── vision pairing (text-only main model + vision sidecar) ───────────────────
# When the backend model cannot take images (e.g. Dory 2.0, Inkling-2-Mini) and
# a vision sidecar is configured (SOPHIA_VISION_URL — the Qwen3-VL llama-server
# alt_serve.sh starts beside text-only mains), image parts of chat requests are
# described by the sidecar first and injected as text, so the main model still
# "sees" the image through the sidecar's understanding.

VISION_URL = (os.environ.get("SOPHIA_VISION_URL") or "").rstrip("/")
VISION_MODEL = os.environ.get("SOPHIA_VISION_MODEL") or ""
VISION_DESCRIBE_PROMPT = (
    "Describe this image thoroughly for a downstream language model that cannot "
    "see it: main subjects and actions; all visible text transcribed verbatim; "
    "layout, colors, objects and spatial relationships; for charts, diagrams or "
    "screenshots include the data, labels and UI elements; anything else needed "
    "to answer questions about the image. Be concrete and complete."
)
_VISION_TEXT_PREFIX = ("[Image description by the vision sidecar — the main model "
                       "cannot see images; answer from this description]\n")
_vision_state = {"checked_at": 0.0, "has_vision": None}
_vision_model_id = ""
_vision_desc_cache = {}
_VISION_CACHE_MAX = 64


def _backend_has_vision():
    """True/False when the backend's /v1/models reports image input; None when
    unknown (query failed or the field is absent). Cached for 60s."""
    now = time.time()
    if _vision_state["has_vision"] is not None and now - _vision_state["checked_at"] < 60:
        return _vision_state["has_vision"]
    has = None
    try:
        status, data = backend_request("GET", "/v1/models", timeout=5)
        if status == 200:
            mid = backend_model()
            for m in (json.loads(data).get("data") or []):
                if mid and m.get("id") != mid:
                    continue
                mods = [str(x).lower() for x in (m.get("input_modalities") or [])]
                has = "image" in mods
                break
    except Exception:
        has = None
    _vision_state.update(checked_at=now, has_vision=has)
    return has


def _vision_conn(sp, timeout):
    if sp.scheme == "https":
        return http.client.HTTPSConnection(sp.hostname, sp.port or 443, timeout=timeout)
    return http.client.HTTPConnection(sp.hostname, sp.port or 80, timeout=timeout)


def _sidecar_model_id():
    global _vision_model_id
    if VISION_MODEL:
        return VISION_MODEL
    if _vision_model_id:
        return _vision_model_id
    try:
        sp = urllib.parse.urlsplit(VISION_URL)
        conn = _vision_conn(sp, 10)
        conn.request("GET", (sp.path or "") + "/models",
                     headers={"Accept": "application/json"})
        resp = conn.getresponse()
        if resp.status == 200:
            models = json.loads(resp.read()).get("data") or []
            if models:
                _vision_model_id = models[0].get("id") or ""
        conn.close()
    except Exception:
        pass
    return _vision_model_id


def _sidecar_describe(image_part):
    """One sidecar round trip: an image_url part -> description text (or None)."""
    import hashlib
    try:
        key = hashlib.sha256(json.dumps(image_part, sort_keys=True).encode()).hexdigest()
    except Exception:
        key = repr(image_part)[:200]
    hit = _vision_desc_cache.get(key)
    if hit is not None:
        return hit
    body = {"model": _sidecar_model_id(), "stream": False, "max_tokens": 768,
            "messages": [{"role": "user",
                          "content": [image_part,
                                      {"type": "text", "text": VISION_DESCRIBE_PROMPT}]}]}
    sp = urllib.parse.urlsplit(VISION_URL)
    conn = _vision_conn(sp, 120)
    try:
        conn.request("POST", (sp.path or "") + "/chat/completions",
                     body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json",
                              "Accept": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            log("vision sidecar HTTP %d: %s" % (resp.status,
                data[:200].decode("utf-8", "replace")))
            return None
        try:
            choices = json.loads(data).get("choices") or [{}]
            msg = choices[0].get("message") or {}
            text = (msg.get("content") or "").strip()
        except Exception:
            text = ""
        if not text:
            return None
        if len(_vision_desc_cache) >= _VISION_CACHE_MAX:
            _vision_desc_cache.clear()
        _vision_desc_cache[key] = text
        return text
    except Exception as e:
        log("vision sidecar call failed: %s" % e)
        return None
    finally:
        conn.close()


def pair_images(messages):
    """Replace image_url parts with sidecar descriptions when the backend cannot
    see images. Returns `messages` unchanged (same object) when no pairing
    happened, so callers can skip re-serializing."""
    if not VISION_URL or not isinstance(messages, list):
        return messages
    if _backend_has_vision() is not False:
        return messages  # backend sees images, or capability unknown: leave as-is
    out = []
    changed = 0
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_content = []
        msg_changed = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                desc = _sidecar_describe(part)
                if desc:
                    changed += 1
                    msg_changed = 1
                    new_content.append({"type": "text",
                                        "text": _VISION_TEXT_PREFIX + desc})
                    continue
                log("vision sidecar could not describe an image; passing the part through")
            new_content.append(part)
        if msg_changed:
            msg = dict(msg)
            msg["content"] = new_content
        out.append(msg)
    if not changed:
        return messages
    log("paired %d image part(s) through the vision sidecar (%s)" % (changed, VISION_URL))
    return out


def backend_ctx():
    global _backend_ctx
    try:
        status, data = backend_request("GET", "/props", timeout=5)
        if status == 200:
            props = json.loads(data)
            n_ctx = int(props.get("n_ctx") or 0)
            if n_ctx > 0:
                _backend_ctx = n_ctx
    except Exception:
        pass
    return _backend_ctx


def turn_token_cap():
    # generation headroom per agent turn, leaving room for prompt + results
    return max(1024, min(4096, _backend_ctx // 2))


# ── tool layer (pattern: ~/repo/sophia src/serve/agent.cpp) ──────────────────

class ToolError(Exception):
    pass


def fail(msg):
    raise ToolError(msg)


def arg_string(args, key):
    val = args.get(key)
    return val if isinstance(val, str) else None


def arg_int(args, key, low, high, fallback):
    val = args.get(key)
    if val is None:
        return fallback
    if isinstance(val, bool):
        fail("'%s' must be an integer" % key)
    if not isinstance(val, int):
        try:
            val = int(str(val).strip())
        except (TypeError, ValueError):
            fail("'%s' must be an integer" % key)
    if val < low or val > high:
        fail("'%s' must be in [%d, %d]" % (key, low, high))
    return val


def human_bytes(n):
    if n < 1024:
        return "%d B" % n
    value = float(n)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            return "%.1f %s" % (value, unit)


class ToolPaths:
    def __init__(self, write_roots):
        self.write_roots = list(write_roots)


def path_inside(candidate, root):
    c, r = str(candidate), str(root)
    if c == r:
        return True
    if not c.startswith(r):
        return False
    return len(c) > len(r) and c[len(r)] == os.sep


def resolve_agent_workspace(requested):
    if not requested or len(requested) > MAX_PATH_BYTES:
        return None
    cand = Path(requested)
    if requested.startswith("~"):
        cand = Path(requested).expanduser()
    try:
        resolved = cand.resolve()
        if resolved.is_dir():
            return resolved
    except OSError:
        pass
    return None


def resolve_tool_path(paths, requested, write):
    if not requested or len(requested) > MAX_PATH_BYTES:
        return None
    if any(ord(c) < 0x20 for c in requested):
        return None
    cand = Path(requested)
    if not cand.is_absolute():
        if not paths.write_roots:
            return None
        cand = paths.write_roots[0] / requested
    try:
        resolved = Path(os.path.normpath(str(cand)))
    except OSError:
        return None
    for root in paths.write_roots:
        if path_inside(resolved, root):
            return resolved
    return None


def read_text_file(path, max_bytes):
    try:
        if not path.is_file():
            fail("not a readable file: %s" % path)
        size = path.stat().st_size
        if size > max_bytes:
            fail("file is %d bytes; limit is %d" % (size, max_bytes))
        data = path.read_bytes()
    except ToolError:
        raise
    except OSError:
        fail("cannot read %s" % path)
    if b"\x00" in data[:8192]:
        fail("binary file: %s" % path)
    return data.decode("utf-8", errors="replace")


def write_text_file(path, text):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as e:
        fail("cannot write %s: %s" % (path, e))


def tool_list_dir(paths, args):
    requested = arg_string(args, "path") or "."
    dirp = resolve_tool_path(paths, requested, False)
    if dirp is None:
        fail("path is outside the workspace or invalid: %s" % requested)
    if not dirp.is_dir():
        fail("not a directory: %s" % requested)
    lines = []
    overflowed = False
    try:
        for entry in sorted(dirp.iterdir(), key=lambda p: p.name):
            if len(lines) >= MAX_LIST_ENTRIES:
                overflowed = True
                break
            try:
                if entry.is_dir():
                    lines.append(entry.name + "/")
                else:
                    lines.append("%s  %s" % (entry.name, human_bytes(entry.stat().st_size)))
            except OSError:
                lines.append(entry.name + "/")
    except OSError:
        fail("cannot list directory: %s" % requested)
    if overflowed:
        lines.append("[showing first %d entries]" % MAX_LIST_ENTRIES)
    if not lines:
        return "(empty directory)"
    return "\n".join(lines)


def tool_read_file(paths, args):
    path_arg = arg_string(args, "path")
    if path_arg is None:
        fail("missing required argument 'path'")
    file = resolve_tool_path(paths, path_arg, False)
    if file is None:
        fail("path is outside the workspace or invalid: %s" % path_arg)
    offset = arg_int(args, "offset", 1, 100000000, 1)
    limit = arg_int(args, "limit", 1, READ_LINE_MAX, READ_LINE_DEFAULT)
    text = read_text_file(file, MAX_READ_FILE_BYTES)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    start = offset - 1
    if start >= len(lines):
        fail("offset %d is past the end of the file (%d lines)" % (offset, len(lines)))
    end = min(len(lines), start + limit)
    window = "\n".join(lines[start:end])
    encoded = window.encode("utf-8", "replace")
    if len(encoded) > READ_OUTPUT_BYTES:
        window = encoded[:READ_OUTPUT_BYTES].decode("utf-8", "replace") + "\n[line window truncated]"
    if start > 0 or end < len(lines):
        window += "\n[showing lines %d-%d of %d]" % (offset, end, len(lines))
    return window


def tool_write_file(paths, args):
    path_arg = arg_string(args, "path")
    content = arg_string(args, "content")
    if path_arg is None:
        fail("missing required argument 'path'")
    if content is None:
        fail("missing required argument 'content'")
    if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
        fail("content exceeds the %d byte limit" % MAX_WRITE_BYTES)
    file = resolve_tool_path(paths, path_arg, True)
    if file is None:
        fail("path is outside the workspace or invalid: %s" % path_arg)
    write_text_file(file, content)
    return "wrote %d bytes to %s" % (len(content.encode("utf-8")), path_arg)


def tool_edit_file(paths, args):
    path_arg = arg_string(args, "path")
    old_string = arg_string(args, "old_string")
    new_string = arg_string(args, "new_string")
    if path_arg is None:
        fail("missing required argument 'path'")
    if not old_string:
        fail("missing required argument 'old_string'")
    if new_string is None:
        fail("missing required argument 'new_string'")
    if max(len(old_string.encode("utf-8")), len(new_string.encode("utf-8"))) > MAX_EDIT_STRING_BYTES:
        fail("old_string/new_string exceed the %d byte limit" % MAX_EDIT_STRING_BYTES)
    file = resolve_tool_path(paths, path_arg, True)
    if file is None:
        fail("path is outside the workspace or invalid: %s" % path_arg)
    text = read_text_file(file, MAX_READ_FILE_BYTES)
    matches = text.count(old_string)
    if matches == 0:
        fail("old_string not found in %s" % path_arg)
    if matches > 1:
        fail("old_string matches %d times in %s; include surrounding context to disambiguate"
             % (matches, path_arg))
    write_text_file(file, text.replace(old_string, new_string, 1))
    return "edited %s (1 replacement)" % path_arg


def edit_old_start_line(paths, args):
    """1-based line where an edit's old_string begins (for UI diff numbering)."""
    path_arg = arg_string(args, "path")
    old_string = arg_string(args, "old_string")
    if not path_arg or not old_string or not paths.write_roots:
        return 0
    file = resolve_tool_path(paths, path_arg, True)
    if file is None:
        return 0
    try:
        text = read_text_file(file, MAX_READ_FILE_BYTES)
    except ToolError:
        return 0
    at = text.find(old_string)
    if at < 0:
        return 0
    return text.count("\n", 0, at) + 1


def run_bash(command, cwd, timeout_s):
    script = "cd %s 2>/dev/null || exit 127\n%s" % (shlex.quote(str(cwd or "/")), command)
    try:
        proc = subprocess.Popen(["/bin/sh", "-c", script],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True)
    except OSError as e:
        fail("spawn failed: %s" % e)
    chunks = []
    state = {"total": 0, "truncated": False}
    lock = threading.Lock()

    def reader():
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                with lock:
                    take = min(len(chunk), BASH_OUTPUT_BYTES - state["total"])
                    if take > 0:
                        chunks.append(chunk[:take])
                        state["total"] += take
                    if take < len(chunk):
                        state["truncated"] = True
        except OSError:
            pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    t.join(timeout=2)
    try:
        proc.stdout.close()
    except OSError:
        pass
    out = b"".join(chunks).decode("utf-8", "replace")
    if state["truncated"]:
        out += "\n[output truncated]"
    if timed_out:
        fail("timed out after %ds" % timeout_s)
    code = proc.returncode
    if code != 0:
        if code is not None and code < 0:
            fail("killed by signal %d" % -code)
        fail("exit code %d%s" % (code, ("\n" + out) if out else ""))
    return out if out else "(no output)"


def tool_bash(paths, args, timeout_s):
    command = arg_string(args, "command")
    if not command:
        fail("missing required argument 'command'")
    if len(command) > MAX_EDIT_STRING_BYTES:
        fail("command exceeds the length limit")
    cwd = paths.write_roots[0] if paths.write_roots else None
    return run_bash(command, cwd, timeout_s)


def html_to_text(html):
    s = html
    for tag in ("script", "style", "noscript", "head", "svg"):
        s = re.sub(r"<%s\b.*?</%s\s*>" % (tag, tag), " ", s, flags=re.S | re.I)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<(?:br|/p|/div|/li|/tr|/h[1-6])\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_mod.unescape(s)
    s = re.sub(r"[ \t\r\f]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def _http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": WEB_AGENT})
    with urllib.request.urlopen(req, timeout=WEB_TIMEOUT_S) as resp:
        data = resp.read(2 * 1024 * 1024)
        charset = resp.headers.get_content_charset() or "utf-8"
    return data.decode(charset, "replace")


def tool_web_fetch(args):
    url = arg_string(args, "url")
    if not url:
        fail("web_fetch requires a 'url'")
    if not url.startswith(("http://", "https://")):
        fail("web_fetch url must start with http:// or https://")
    try:
        body = _http_get(url)
    except Exception as e:
        fail("fetch failed: %s" % e)
    text = html_to_text(body)
    if len(text) > WEB_MAX_CHARS:
        text = text[:WEB_MAX_CHARS] + "\n[truncated]"
    return text or "(empty response)"


def tool_web_search(args):
    q = arg_string(args, "query")
    if not q:
        fail("web_search requires a 'query'")
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q)
    try:
        page = _http_get(url)
    except Exception as e:
        fail("web search failed: %s" % e)
    out = "Web search results for: %s\n\n" % q
    n = 0
    pattern = r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]*)"[^>]*>(.*?)</a>'
    for m in re.finditer(pattern, page, re.S):
        href, title = m.group(1), html_to_text(m.group(2))
        if "uddg=" in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
            href = (qs.get("uddg") or [href])[0]
        if href or title:
            n += 1
            out += "%d. %s\n   %s\n" % (n, title, href)
        if n >= 8:
            break
    if n == 0:
        text = html_to_text(page)[:WEB_MAX_CHARS]
        return "No parsed results; raw page text:\n" + text
    out += "\nUse web_fetch on a result URL to read the full page."
    return out


# ── tool schemas (mirrors agent_tool_schemas in ~/repo/sophia) ───────────────

def function_schema(name, description, parameters):
    return {"type": "function",
            "function": {"name": name, "description": description, "parameters": parameters}}


def string_property(description):
    return {"type": "string", "description": description}


def agent_tool_schemas(include_bash, read_only, allow_task=False):
    tools = [function_schema(
        "read_file", "Read a UTF-8 text file from the workspace. Returns a line window of the file.",
        {"type": "object",
         "properties": {"path": {"type": "string",
                                 "description": "File path relative to the workspace, or absolute inside it."},
                        "offset": {"type": "integer",
                                   "description": "First line to read (1-based, default 1)."},
                        "limit": {"type": "integer",
                                  "description": "Maximum lines to return (default 2000, max 5000)."}},
         "required": ["path"], "additionalProperties": False})]
    if not read_only:
        tools.append(function_schema(
            "write_file", "Create or overwrite a file in the workspace with the given content.",
            {"type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "File path relative to the workspace, or absolute inside it."},
                            "content": {"type": "string", "description": "Full file content."}},
             "required": ["path", "content"], "additionalProperties": False}))
        tools.append(function_schema(
            "edit_file",
            "Replace an exact string in a workspace file. old_string must match exactly once.",
            {"type": "object",
             "properties": {"path": {"type": "string",
                                     "description": "File path relative to the workspace, or absolute inside it."},
                            "old_string": {"type": "string",
                                           "description": "Exact text to replace; include surrounding context."},
                            "new_string": {"type": "string", "description": "Replacement text."}},
             "required": ["path", "old_string", "new_string"], "additionalProperties": False}))
    tools.append(function_schema(
        "list_dir", "List directory entries. Omit path for the workspace root.",
        {"type": "object",
         "properties": {"path": {"type": "string",
                                     "description": "Directory relative to the workspace, or absolute inside it."}},
         "additionalProperties": False}))
    tools.append(function_schema(
        "set_workspace",
        "Change the active workspace root to another directory. Call this when the user asks to "
        "switch workspaces; it takes effect immediately and persists for the rest of the run.",
        {"type": "object",
         "properties": {"path": {"type": "string",
                                     "description": "Directory to switch to; '~' expands to the home directory."}},
         "required": ["path"], "additionalProperties": False}))
    tools.append(function_schema(
        "web_fetch",
        "Fetch a URL over HTTP(S) and return its readable text content. Use for research: "
        "read an article, doc, or page the user names or that you found via web_search.",
        {"type": "object",
         "properties": {"url": {"type": "string", "description": "Absolute http(s) URL to fetch."}},
         "required": ["url"], "additionalProperties": False}))
    tools.append(function_schema(
        "web_search",
        "Search the web and return a ranked list of result titles, URLs, and snippets. "
        "Use it to find sources for a research question, then web_fetch the promising ones.",
        {"type": "object",
         "properties": {"query": {"type": "string", "description": "Search query."}},
         "required": ["query"], "additionalProperties": False}))
    if include_bash and not read_only:
        tools.append(function_schema(
            "bash",
            "Run a shell command with the workspace as the working directory; stdout and stderr are merged.",
            {"type": "object",
             "properties": {"command": {"type": "string", "description": "Shell command to run."}},
             "required": ["command"], "additionalProperties": False}))
    if allow_task:
        tools.append(function_schema(
            "task",
            "Spawn a subagent to work on a self-contained task. The subagent runs with a fresh "
            "context and its own tool budget; it cannot see this conversation and cannot talk to "
            "the user. Include everything it needs (paths, constraints, expected output) in the "
            "prompt. Use it for work that would flood this context: searches, bulk reads, "
            "independent side tasks. Its final report comes back as the tool result.",
            {"type": "object",
             "properties": {"description": {"type": "string",
                                            "description": "Short 3-5 word label for the task, shown to the user."},
                            "prompt": {"type": "string",
                                       "description": "The complete task for the subagent."}},
             "required": ["description", "prompt"], "additionalProperties": False}))
    return tools


class AgentRun:
    """Per-request agent state (workspace can move via set_workspace)."""

    def __init__(self, workspace, bash, read_only, max_turns, bash_timeout):
        self.workspace = workspace
        self.bash = bash
        self.read_only = read_only
        self.max_turns = max_turns
        self.bash_timeout = bash_timeout

    def paths(self):
        return ToolPaths([self.workspace] if self.workspace else [])


def agent_execute_tool(run, name, arguments):
    """Returns (ok, output); converts ToolError into a failed outcome."""
    if run.read_only and name in ("write_file", "edit_file", "bash"):
        return False, "read-only (plan) mode: this tool is disabled"
    paths = run.paths()
    if not paths.write_roots:
        return False, "agent workspace is unavailable"
    try:
        if name == "list_dir":
            return True, tool_list_dir(paths, arguments)
        if name == "read_file":
            return True, tool_read_file(paths, arguments)
        if name == "write_file":
            return True, tool_write_file(paths, arguments)
        if name == "edit_file":
            return True, tool_edit_file(paths, arguments)
        if name == "bash":
            if not run.bash:
                return False, "the bash tool is disabled on this server"
            return True, tool_bash(paths, arguments, run.bash_timeout)
        if name == "web_fetch":
            return True, tool_web_fetch(arguments)
        if name == "web_search":
            return True, tool_web_search(arguments)
        return False, "unknown tool '%s'" % name
    except ToolError as e:
        return False, str(e)
    except Exception as e:  # tool bugs must not kill the run
        return False, "tool error: %s" % e


def agent_platform():
    sysname = platform.system()
    machine = platform.machine()
    base = {"Linux": "Linux", "Darwin": "macOS", "Windows": "Windows"}.get(sysname, sysname)
    return base + (" " + machine if machine and machine not in ("", "x86_64") else "")


def agent_system_prompt(run, model_id, allow_task=False):
    prompt = ("You are Sophia agent, the coding agent built into the sophia-njn stack "
              "(qwen4-engine + agentd), a local LLM inference engine.\n")
    prompt += ("Identify yourself as \"Sophia Agent-%s\" when communicating with other agents.\n"
               % run.workspace.name)
    prompt += ("You run inside a native agent harness: the tool calls you emit are executed server-side, "
               "and their results are fed back to you automatically, turn after turn, until you "
               "answer without tools.\n\n")
    if run.read_only:
        prompt += ("Mode: PLAN (read-only). Investigate the codebase, answer questions, and propose "
                   "a plan; the write and shell tools are disabled, so you cannot modify anything.\n")
    else:
        prompt += ("Mode: BUILD (read-write). You may inspect, create, and modify files and run "
                   "shell commands.\n")
    prompt += "\nEnvironment:\n"
    prompt += "- Workspace (your current working directory): %s\n" % run.workspace
    prompt += "  Relative paths resolve here, and `pwd` in bash reports this directory.\n"
    prompt += "- Platform: %s\n" % agent_platform()
    prompt += "- Model: %s\n" % model_id
    if run.read_only:
        prompt += ("- Tools: list_dir, read_file, set_workspace, web_search, web_fetch "
                   "(PLAN mode: read-only — write_file, edit_file, and bash are unavailable)\n")
    else:
        tool_list = "list_dir, read_file, write_file, edit_file, set_workspace, web_search, web_fetch"
        if run.bash:
            tool_list += ", bash"
        prompt += "- Tools: %s\n" % tool_list
    if allow_task:
        prompt += ("- Tools: task (spawn a subagent for self-contained work; it reports back)\n")
    prompt += "- File tools are confined to the workspace root above.\n"
    prompt += "- Turn budget for this task: at most %d model calls.\n" % run.max_turns
    prompt += ("\nRules:\n"
               "- Answer questions about your environment from the block above; verify with tools "
               "when it matters.\n"
               "- If the user asks to change your workspace, call set_workspace with the requested "
               "directory; it takes effect immediately and later file tools use it.\n")
    if run.read_only:
        prompt += ("- PLAN mode is read-only: gather context and answer; when the user wants changes, "
                   "describe them as a plan instead of attempting them.\n")
    else:
        prompt += ("- Inspect before editing: list_dir and read_file first, then make the smallest "
                   "safe change.\n"
                   "- Prefer edit_file for targeted changes; use write_file only for new files or "
                   "full rewrites.\n")
    prompt += ("- You have internet access: for research or anything about current/live events, use "
               "web_search to find sources and web_fetch to read pages. Never claim you cannot "
               "access the internet.\n")
    if run.bash and not run.read_only:
        prompt += ("- Use bash for builds, tests, and other shell work; it runs inside the "
                   "workspace.\n")
    prompt += ("- As you work, narrate meaningful progress in your visible text: state assumptions, "
               "surface discoveries, tradeoffs, or blockers as they happen, in one or two "
               "sentences. Do not narrate routine reads, searches, or edits.\n"
               "- Keep changes consistent with the existing code style.\n"
               "- When the task is done, reply with a short summary of what you did. "
               "Do not call tools in the final reply.\n")
    return prompt


def subagent_system_prompt(run, description):
    prompt = ("You are a subagent spawned by the Sophia agent to complete one task.\n"
              "You have a fresh context; the parent agent and the user cannot see your "
              "reasoning, only your final report.\n\n")
    prompt += "Task: %s\n\n" % description
    prompt += "Environment:\n"
    prompt += "- Workspace (your current working directory): %s\n" % run.workspace
    prompt += "- Platform: %s\n" % agent_platform()
    prompt += "- Model: %s\n" % backend_model()
    if run.read_only:
        prompt += ("- Mode: PLAN (read-only). Tools: list_dir, read_file, set_workspace, "
                   "web_search, web_fetch. Gather information and report; change nothing.\n")
    else:
        tool_list = "list_dir, read_file, write_file, edit_file, set_workspace, web_search, web_fetch"
        if run.bash:
            prompt += "- Mode: BUILD. Tools: %s, bash.\n" % tool_list
        else:
            prompt += "- Mode: BUILD. Tools: %s.\n" % tool_list
    prompt += "- Turn budget for this task: at most %d model calls.\n" % run.max_turns
    prompt += ("\nRules:\n"
               "- Work autonomously: do not ask questions; make reasonable assumptions and "
               "note them in your report.\n"
               "- Inspect before editing: list_dir and read_file first, then make the smallest "
               "safe change.\n"
               "- Use the web tools for anything about current/live events.\n"
               "- When done, reply with a concise report: what you did, key findings, files "
               "changed (with paths), and anything the parent agent must know. Do not call "
               "tools in the final reply.\n")
    return prompt


# ── agent loop plumbing ───────────────────────────────────────────────────────

class ClientGone(Exception):
    pass


class AgentAbort(Exception):
    pass


def estimate_tokens(text):
    if not text:
        return 0
    return len(text) // 3 + 4  # rough for mixed code/prose; conservative enough


def head_text(text, cap):
    data = text.encode("utf-8", "replace")
    if len(data) <= cap:
        return text
    return data[:cap].decode("utf-8", "replace") + "\n[truncated]"


def compact_tool_results(messages):
    """Collapse all but the newest VERBATIM_TOOL_RESULTS tool results."""
    call_names = {}
    tool_count = 0
    for msg in messages:
        for call in msg.get("tool_calls") or []:
            call_names[call.get("id")] = (call.get("function") or {}).get("name", "?")
        if msg.get("role") == "tool":
            tool_count += 1
    if tool_count <= VERBATIM_TOOL_RESULTS:
        return
    collapse_through = tool_count - VERBATIM_TOOL_RESULTS
    seen = 0
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        seen += 1
        if seen > collapse_through:
            return
        content = msg.get("content", "")
        if not isinstance(content, str) or content.startswith(TOOL_STUB_PREFIX):
            continue
        name = call_names.get(msg.get("tool_call_id"), "?")
        msg["content"] = "%s%s, %d bytes]" % (TOOL_STUB_PREFIX, name, len(content))


def split_turns(messages):
    """Split into leading system messages + turn blocks.

    A block starts at each user message and carries its assistant/tool
    follow-ups, so cutting on block edges never orphans a tool result from
    the assistant tool_calls that produced it.
    """
    sysmsgs = []
    i = 0
    while i < len(messages) and isinstance(messages[i], dict) \
            and messages[i].get("role") == "system":
        sysmsgs.append(messages[i])
        i += 1
    blocks = []
    cur = None
    for m in messages[i:]:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user" or cur is None:
            cur = [m]
            blocks.append(cur)
        else:
            cur.append(m)
    return sysmsgs, blocks


COMPACT_DIGEST_MARK = "[compacted-earlier-conversation]"


def _block_digest(block):
    """One-line recap of a dropped turn block: first user ask + first assistant reply."""
    user_txt = asst_txt = ""
    for m in block:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        role = m.get("role")
        if m.get("role") == "user" and not user_txt:
            user_txt = " ".join(content.split())[:140]
        elif m.get("role") == "assistant" and not asst_txt:
            asst_txt = " ".join(content.split())[:140]
    parts = []
    if user_txt:
        parts.append("user: " + user_txt)
    if asst_txt:
        parts.append("agent: " + asst_txt)
    return " — ".join(parts)


def _compaction_digest(dropped, cap=640):
    """Bounded recap of the turn blocks compact_history is about to drop."""
    lines, used = [], 0
    for block in dropped:
        line = _block_digest(block)
        if not line:
            continue
        if used + len(line) > cap:
            break
        lines.append("- " + line)
        used += len(line) + 2
    if not lines:
        return ""
    return (COMPACT_DIGEST_MARK + "\nEarlier turns were compacted to fit the context "
            "window. Recap of what was covered before:\n" + "\n".join(lines))


def _merge_digest_into(sysmsgs, digest):
    """Append digest lines to an existing digest system message, or add a new one."""
    for i, sm in enumerate(sysmsgs):
        c = sm.get("content") if isinstance(sm, dict) else None
        if isinstance(c, str) and c.startswith(COMPACT_DIGEST_MARK):
            lines = c.split("\n")
            have = set(lines)
            for ln in digest.split("\n"):
                if ln.startswith("- ") and ln not in have:
                    lines.append(ln)
            merged = "\n".join(lines)[:1400]
            return sysmsgs[:i] + [{"role": "system", "content": merged}] + sysmsgs[i + 1:]
    return sysmsgs + [{"role": "system", "content": digest}]


def compact_history(messages, budget):
    """Fit a conversation into `budget` estimated tokens the way chat harnesses do.

    Cuts whole turns off the front (a user message plus its assistant/tool
    follow-ups); system messages always stay; the conversation never starts
    mid-exchange and tool results are never orphaned. Dropped turns are
    summarized into a compact recap system message, so the model keeps a
    memory of what was agreed on instead of silently losing earlier context.
    """
    if not isinstance(messages, list) or not messages:
        return messages
    sysmsgs, blocks = split_turns(messages)
    block_toks = [sum(estimate_msg_tokens(m) for m in b) for b in blocks]
    fixed = sum(estimate_msg_tokens(m) for m in sysmsgs)
    if fixed + sum(block_toks) <= budget:
        return messages
    keep = len(blocks)
    while keep > 1 and fixed + sum(block_toks[len(blocks) - keep:]) > budget:
        keep -= 1
    dropped = blocks[:len(blocks) - keep]
    kept = [m for b in blocks[len(blocks) - keep:] for m in b]
    if dropped:
        digest = _compaction_digest(dropped)
        if digest:
            sysmsgs = _merge_digest_into(sysmsgs, digest)
    return sysmsgs + kept


# ── decode telemetry ──────────────────────────────────────────────────────────
# The web HUD reads tok/s from two places: the `harness` SSE event at the end of
# an agent run, and `last_request` on /v1/stats. Both are fed from here.

_TELEMETRY_LOCK = threading.Lock()
LAST_REQUEST = {}


def record_request(tel):
    with _TELEMETRY_LOCK:
        LAST_REQUEST.update(tel)


def last_request_snapshot():
    with _TELEMETRY_LOCK:
        return dict(LAST_REQUEST)


def stream_chat_turn(messages, tools, effort, cancel_check, on_delta, tel=None):
    """One backend chat-completions call, streamed.

    Pushes deltas through on_delta(kind, text) with kind in {reasoning, content}.
    Returns (content, tool_calls); tool_calls is a list of {id, name, arguments}
    accumulated across the stream. If `tel` is a dict, fills it with decode
    timings (ttft_s, decode_s, generated_tokens, decode_tok_s).
    """
    # text-only backend + vision sidecar: images ride the sidecar's understanding
    messages = pair_images(messages)
    body = {"model": backend_model(), "messages": messages, "stream": True,
            "max_tokens": turn_token_cap()}
    if tools:
        body["tools"] = tools
    if effort:
        mapped = EFFORT_MAP.get(effort, effort)
        if mapped in ("xhigh", "high", "low", "off"):
            body["chat_template_kwargs"] = {"reasoning_effort": mapped}

    payload = json.dumps(body).encode()
    t0 = time.monotonic()
    t_first = t_last = None
    n_tok = 0
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if _upstream["key"]:
        headers["Authorization"] = "Bearer " + _upstream["key"]
    conn = backend_conn(900)
    try:
        conn.request("POST", upstream_path("/v1/chat/completions"), body=json.dumps(body).encode(),
                     headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(4096).decode("utf-8", "replace")
            try:
                msg = json.loads(err_body).get("error", {}).get("message") or err_body
            except Exception:
                msg = err_body or ("backend HTTP %d" % resp.status)
            raise AgentAbort(msg or ("backend HTTP %d" % resp.status))

        content_parts = []
        tool_calls = {}  # index -> {id, name, arguments}
        buf = b""
        while True:
            if cancel_check():
                raise ClientGone()
            try:
                chunk = resp.read1(4096)
            except AttributeError:
                chunk = resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                frame, buf = buf.split(b"\n\n", 1)
                for raw in frame.split(b"\n"):
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if not data or data == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    if obj.get("error"):
                        err = obj["error"]
                        raise AgentAbort(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") \
                            or delta.get("tool_calls"):
                        n_tok += 1
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                        t_last = now
                    if delta.get("reasoning_content"):
                        on_delta("reasoning", delta["reasoning_content"])
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                        on_delta("content", delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
        if tel is not None and t_first is not None:
            span = max(t_last - t_first, 1e-6)
            tel.update({"generated_tokens": n_tok,
                        "ttft_s": t_first - t0,
                        "decode_s": span,
                        "decode_tok_s": (n_tok - 1) / span if n_tok > 1 else float(n_tok)})
        calls = [tool_calls[i] for i in sorted(tool_calls) if tool_calls[i]["name"]]
        return "".join(content_parts), calls
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ── shared turn loop (top-level runs and subagents alike) ────────────────────

def merge_tel_stats(stats, tel):
    """Accumulate one decode-telemetry dict into a run-level stats dict."""
    stats["tokens"] = stats.get("tokens", 0) + int(tel.get("generated_tokens", 0))
    stats["decode_s"] = stats.get("decode_s", 0.0) + float(tel.get("decode_s", 0.0))
    if stats.get("ttft_s") is None and tel.get("ttft_s"):
        stats["ttft_s"] = tel["ttft_s"]


def merge_stats(dst, src):
    """Accumulate one run-level stats dict into another."""
    dst["tokens"] = dst.get("tokens", 0) + src.get("tokens", 0)
    dst["decode_s"] = dst.get("decode_s", 0.0) + src.get("decode_s", 0.0)
    if dst.get("ttft_s") is None and src.get("ttft_s"):
        dst["ttft_s"] = src["ttft_s"]


def agent_turn_loop(messages, tools, run, effort, cancel_check, on_delta, on_event,
                    max_turns, deadline, stats=None, execute=None):
    """Drive the tool loop until the model answers without tools.

    on_event(name, data) receives 'turn', 'tool_call', 'tool_result', and
    'workspace_changed'. execute(name, arguments, call_id) runs one tool call
    and returns (ok, output); the default is agent_execute_tool. stats (an
    optional dict) accumulates decode telemetry.

    Returns (status, content, turns_used); status is 'complete', 'max_turns',
    'timeout', or 'error' (content is then the error message). Raises
    ClientGone when the client goes away.
    """
    turns_used = 0
    tool_result_bytes = 0
    call_seq = 0

    def dispatch(name, arguments, call_id):
        if execute is not None:
            return execute(name, arguments, call_id)
        return agent_execute_tool(run, name, arguments)

    for turn in range(1, max_turns + 1):
        if time.time() >= deadline:
            return "timeout", "", turns_used
        turns_used = turn
        compact_tool_results(messages)
        messages = compact_history(messages, int(_backend_ctx * 0.9) - turn_token_cap())
        on_event("turn", {"turn": turn})
        tel = {}
        try:
            content, calls = stream_chat_turn(messages, tools, effort, cancel_check,
                                              on_delta, tel=tel)
        except AgentAbort as e:
            return "error", str(e), turn - 1
        if stats is not None:
            merge_tel_stats(stats, tel)
        if not calls:
            return "complete", content, turn
        assistant_msg = {"role": "assistant", "tool_calls": []}
        if content:
            assistant_msg["content"] = content
        messages.append(assistant_msg)
        for call in calls:
            call_seq += 1
            call_id = call.get("id") or ("call_%d" % call_seq)
            call_args = call.get("arguments") or "{}"
            assistant_msg["tool_calls"].append(
                {"id": call_id, "type": "function",
                 "function": {"name": call["name"], "arguments": call_args}})
            try:
                arguments = json.loads(call_args)
                if not isinstance(arguments, dict):
                    arguments = {}
            except Exception:
                arguments = {}
            event = {"id": call_id, "name": call["name"], "arguments": call_args}
            if call["name"] == "edit_file":
                start_line = edit_old_start_line(run.paths(), arguments)
                if start_line > 0:
                    event["start_line"] = start_line
            on_event("tool_call", event)

            if call["name"] == "set_workspace":
                ws_path = arguments.get("path")
                target = resolve_agent_workspace(ws_path) if isinstance(ws_path, str) else None
                if target is None:
                    ok = False
                    output = ("workspace is not a readable directory: %s" % ws_path
                              if ws_path else "missing required argument 'path'")
                else:
                    run.workspace = target
                    ok, output = True, "workspace set to %s" % target
                    on_event("workspace_changed", {"workspace": str(target)})
            else:
                ok, output = dispatch(call["name"], arguments, call_id)

            log("tool=%s ok=%d out_bytes=%d" % (call["name"], int(ok), len(output)))
            on_event("tool_result", {"id": call_id, "name": call["name"], "ok": ok,
                                     "output": head_text(output, EVENT_OUTPUT_BYTES)})
            if tool_result_bytes >= TOTAL_TOOL_RESULT_BYTES:
                tool_content = "[omitted: cumulative tool-output budget exhausted]"
            else:
                tool_content = head_text(output, min(TOOL_RESULT_BYTES,
                                                     TOTAL_TOOL_RESULT_BYTES - tool_result_bytes))
                tool_result_bytes += len(tool_content.encode("utf-8"))
            messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})

    # turn budget exhausted: one tool-less summary turn
    messages.append({"role": "user",
                     "content": "You have reached the tool-call limit. Do not call any more tools; "
                                "give your final answer to the user now from what you have found."})
    final_content = ""
    try:
        tel = {}
        final_content, _ = stream_chat_turn(messages, [], effort, cancel_check,
                                            lambda kind, text: None, tel=tel)
        if stats is not None:
            merge_tel_stats(stats, tel)
    except (AgentAbort, ClientGone):
        pass
    return "max_turns", final_content, max_turns


def run_subagent(parent_run, arguments, call_id, depth, deadline, emit, cancel_check, effort,
                 stats=None):
    """Run one nested agent run for a `task` tool call.

    The child gets a fresh context, its own tool budget, and (while depth
    allows) its own task tool. Progress streams as sub_start/sub_delta/
    sub_tool_call/sub_tool_result/sub_done events tagged with call_id.
    Decode telemetry merges into `stats` when given. Returns (ok, report)
    for the parent's tool result.
    """
    prompt = arguments.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return False, "missing required argument 'prompt'"
    description = arguments.get("description")
    if not isinstance(description, str) or not description.strip():
        description = "subagent"
    max_turns = max(1, min(AGENT_SUBAGENT_TURNS, parent_run.max_turns))
    child = AgentRun(parent_run.workspace, parent_run.bash, parent_run.read_only,
                     max_turns, AGENT_BASH_TIMEOUT)
    allow_task = depth < AGENT_SUBAGENT_DEPTH
    tools = agent_tool_schemas(child.bash, child.read_only, allow_task=allow_task)
    messages = [{"role": "system", "content": subagent_system_prompt(child, description)},
                {"role": "user", "content": prompt}]

    def on_delta(kind, text):
        emit("sub_delta", {"id": call_id, "kind": kind, "text": text})

    def on_event(name, data):
        if name == "turn":
            emit("sub_turn", {"id": call_id, "turn": data.get("turn")})
        elif name == "tool_call":
            emit("sub_tool_call", {"id": call_id, "name": data.get("name"),
                                     "arguments": data.get("arguments")})
        elif name == "tool_result":
            emit("sub_tool_result", {"id": call_id, "name": data.get("name"),
                                       "ok": data.get("ok"), "output": data.get("output")})
        # workspace_changed stays child-local: it must not move the parent.

    def execute(name, arguments, cid):
        if name == "task":
            return run_subagent(child, arguments, cid, depth + 1, deadline, emit,
                                cancel_check, effort, stats=child_stats)
        return agent_execute_tool(child, name, arguments)

    child_stats = {}
    status, content, turns = agent_turn_loop(
        messages, tools, child, effort, cancel_check, on_delta, on_event,
        max_turns, deadline, stats=child_stats, execute=execute)
    if stats is not None:
        merge_stats(stats, child_stats)

    if content:
        report = content
        ok = status in ("complete", "max_turns")
    elif status == "error":
        report, ok = "subagent error: %s" % content, False
    else:
        report, ok = "subagent stopped (%s) without a report" % status, False
    emit("sub_done", {"id": call_id, "ok": ok, "status": status, "turns": turns})
    return ok, report


# ── POST /v1/agent ────────────────────────────────────────────────────────────

def handle_agent(handler, body):
    task = body.get("task")
    if not isinstance(task, str) or not task:
        handler.send_json(400, {"error": {"message": "'task' must be a non-empty string",
                                             "type": "invalid_request_error"}})
        return

    max_turns = AGENT_MAX_TURNS
    if isinstance(body.get("max_turns"), int) and not isinstance(body.get("max_turns"), bool):
        max_turns = max(1, min(256, body["max_turns"]))
    timeout_s = AGENT_TIMEOUT_DEFAULT_S
    if isinstance(body.get("timeout_s"), int) and not isinstance(body.get("timeout_s"), bool):
        timeout_s = max(1, min(AGENT_TIMEOUT_MAX_S, body["timeout_s"]))
    effort = body.get("effort") if isinstance(body.get("effort"), str) else ""
    read_only = bool(body.get("read_only", AGENT_READ_ONLY))

    workspace = AGENT_WORKSPACE_DEFAULT
    if isinstance(body.get("workspace"), str) and body["workspace"]:
        resolved = resolve_agent_workspace(body["workspace"])
        if resolved is None:
            handler.send_json(400, {"error": {"message": "'workspace' is not a readable directory: "
                                                        + body["workspace"],
                                              "type": "invalid_request_error"}})
            return
        workspace = resolved

    history = []
    hist_raw = body.get("history")
    if isinstance(hist_raw, list):
        chars = 0
        for msg in hist_raw:
            role = msg.get("role") if isinstance(msg, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            if role not in ("user", "assistant") or not isinstance(content, str):
                handler.send_json(400, {"error": {"message": "'history' entries must be "
                                                             "{role: user|assistant, content: string}",
                                                      "type": "invalid_request_error"}})
                return
            history.append({"role": role, "content": content})
            chars += len(content)
        while chars > HISTORY_MAX_CHARS and len(history) > 2:
            chars -= len(history[0]["content"])
            history.pop(0)

    read_only = bool(body.get("read_only", AGENT_READ_ONLY))
    run = AgentRun(workspace, AGENT_BASH, read_only, max_turns, AGENT_BASH_TIMEOUT)
    allow_task = AGENT_SUBAGENT_DEPTH > 0
    tools = agent_tool_schemas(run.bash, run.read_only, allow_task=allow_task)

    messages = [{"role": "system",
                 "content": agent_system_prompt(run, backend_model(), allow_task=allow_task)}]
    custom_system = body.get("system")
    if isinstance(custom_system, str) and custom_system.strip():
        messages.append({"role": "system", "content": custom_system.strip()})
    messages.extend(history)
    messages.append({"role": "user", "content": task})

    handler.begin_sse()
    gone = threading.Event()

    def emit(event, data):
        if gone.is_set():
            raise ClientGone()
        try:
            handler.sse_event(event, data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            gone.set()
            raise ClientGone()

    def cancel_check():
        return gone.is_set()

    def on_delta(kind, text):
        emit("delta", {"reasoning" if kind == "reasoning" else "content": text})

    try:
        tool_names = [t["function"]["name"] for t in tools]
        emit("start", {"workspace": str(run.workspace), "roots": [str(run.workspace)],
                       "max_turns": run.max_turns, "bash": run.bash, "read_only": run.read_only,
                       "tools": tool_names})

        deadline = time.time() + timeout_s
        run_t0 = time.time()
        stats = {}

        def execute_tool(name, arguments, call_id):
            if name == "task":
                return run_subagent(run, arguments, call_id, 1, deadline, emit,
                                    cancel_check, effort, stats=stats)
            return agent_execute_tool(run, name, arguments)

        status, content, turns_used = agent_turn_loop(
            messages, tools, run, effort, cancel_check, on_delta, emit,
            run.max_turns, deadline, stats=stats, execute=execute_tool)

        tel = {"generated_tokens": stats.get("tokens", 0),
               "decode_s": stats.get("decode_s", 0.0),
               "ttft_s": stats.get("ttft_s") or 0.0}
        if stats.get("decode_s", 0.0) > 0:
            tel["decode_tok_s"] = tel["generated_tokens"] / stats["decode_s"]
        record_request(tel)
        try:
            emit("harness", {"usage": {"completion_tokens": tel["generated_tokens"],
                                       "prompt_tokens": 0},
                             "first_byte_ms": int(tel["ttft_s"] * 1000),
                             "total_ms": int((time.time() - run_t0) * 1000)})
        except ClientGone:
            pass
        if status == "error":
            emit("error", {"message": content})
        done_extra = {"content": content} if content else {}
        emit("done", dict({"status": status, "turns": turns_used}, **done_extra))
    except ClientGone:
        log("agent run cancelled by client")
    except Exception as e:  # keep the server alive no matter what
        log("agent run error: %s" % e)
        try:
            emit("error", {"message": str(e)})
            emit("done", {"status": "error", "turns": 0})
        except Exception:
            pass


def estimate_msg_tokens(msg):
    content = msg.get("content")
    if isinstance(content, str):
        return len(content) // 3 + 8
    if isinstance(content, list):
        return sum(len(json.dumps(x)) // 3 + 8 for x in content)
    return 8


# ── HTTP server ───────────────────────────────────────────────────────────────

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authenticate",
              "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"}

MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
        ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8", ".woff": "font/woff",
        ".woff2": "font/woff2", ".map": "application/json"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "agentd/1.0"

    def log_message(self, fmt, *args):
        pass  # quiet; agentd logs its own lines

    # ── helpers ──

    def send_json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def begin_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def sse_event(self, event, data):
        frame = "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))
        self.wfile.write(frame.encode())
        self.wfile.flush()

    def agent_info(self):
        return {"workspace": str(AGENT_WORKSPACE_DEFAULT),
                "bash": AGENT_BASH and not AGENT_READ_ONLY,
                "read_only": AGENT_READ_ONLY,
                "max_turns": AGENT_MAX_TURNS}

    def read_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(length) if length > 0 else b""

    def parse_body_json(self):
        raw = self.read_body()
        if not raw:
            return {}
        try:
            obj = json.loads(raw)
        except Exception:
            return None
        return obj if isinstance(obj, dict) else None

    def route_models(self):
        """The backend's model list with vision BORROWED from the sidecar: a
        text-only main model (dory, inkling-2) is advertised image-capable while
        SOPHIA_VISION_URL is configured, because pair_images() routes every
        image through the sidecar. Clients (web, TUI, opencode) then allow
        image input exactly when it actually works."""
        status, data = backend_request("GET", "/v1/models")
        if status != 200:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
            return
        try:
            obj = json.loads(data)
        except ValueError:
            obj = None
        else:
            obj = obj if isinstance(obj, dict) else None
        if obj is not None and VISION_URL and _sidecar_model_id():
            for m in obj.get("data") or []:
                if not isinstance(m, dict):
                    continue
                mods = [str(x).lower() for x in (m.get("input_modalities") or [])]
                if "image" not in mods:
                    m["input_modalities"] = sorted(set(mods + ["image"]))
                m["vision_sidecar"] = _sidecar_model_id()
        self.send_json(200, obj if obj is not None else {"object": "list", "data": []})

    # ── routing ──

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            return self.route_health()
        if path == "/v1/stats":
            return self.route_stats()
        if path == "/v1/logs":
            return self.send_json(200, {"logs": []})
        if path == "/v1/upstream":
            return self.send_json(200, {"upstream": _upstream["base"], "model": _upstream["model"],
                                        "key_set": bool(_upstream["key"])})
        if path == "/v1/upstream/models":
            return self.route_upstream_models()
        if path == "/v1/models":
            return self.route_models()
        if path in ("/", "/index.html"):
            return self.route_static("index.html")
        rel = path.lstrip("/")
        if rel:
            candidate = (UI_DIR / rel).resolve()
            if candidate.is_file() and candidate.is_relative_to(UI_DIR):
                return self.route_static(rel)
        return self.proxy("GET")

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/v1/agent":
            return self.route_agent()
        if path == "/v1/upstream":
            return self.route_upstream_apply()
        if path == "/v1/upstream/test":
            return self.route_upstream_test()
        return self.proxy("POST")

    def do_PUT(self):
        return self.proxy("PUT")

    def do_DELETE(self):
        return self.proxy("DELETE")

    def do_HEAD(self):
        return self.proxy("HEAD")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ── route helpers ──

    def route_static(self, rel):
        path = UI_DIR / rel
        try:
            data = path.read_bytes()
        except OSError:
            return self.send_json(404, {"error": {"message": "not found", "type": "not_found_error"}})
        ext = path.suffix.lower()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(ext, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache" if ext == ".html" else "public, max-age=60")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def route_health(self):
        agent = {"agent": self.agent_info()}
        try:
            status, data = backend_request("GET", "/health", timeout=5)
            if status != 200:
                raise ValueError
            try:
                obj = json.loads(data)
                if not isinstance(obj, dict):
                    raise ValueError
                obj.update(agent)
                data = json.dumps(obj).encode()
            except Exception:
                pass
        except Exception:
            data = json.dumps({"status": "loading", **agent}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def route_stats(self):
        stats = None
        try:
            stats = json.loads((UI_DIR / "v1" / "stats").read_text())
        except Exception:
            stats = None
        if not isinstance(stats, dict):
            stats = {"model": backend_model()}
        stats["agent"] = self.agent_info()
        stats["last_request"] = last_request_snapshot()
        self.send_json(200, stats)

    def route_upstream_models(self):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        base = (qs.get("base") or [""])[0] or _upstream["base"]
        if not base:
            return self.send_json(200, {"data": []})
        base = norm_upstream_base(base)
        if not base:
            return self.send_json(400, {"error": {"message": "base must be an http(s) URL"}})
        try:
            req = urllib.request.Request(base.rstrip("/") + "/models",
                                         headers={"User-Agent": WEB_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            self.send_json(502, {"error": {"message": "upstream unreachable: %s" % e}})

    def route_upstream_apply(self):
        """POST /v1/upstream — make an upstream the active backend (Models dialog Apply)."""
        body = self.parse_body_json()
        if not isinstance(body, dict):
            return self.send_json(400, {"error": {"message": "body must be a JSON object"}})
        base = norm_upstream_base(body.get("upstream") or "")
        if not base:
            return self.send_json(400, {"error": {"message": "upstream must be an http(s) URL"}})
        sp = urllib.parse.urlsplit(base)
        if sp.port == PORT and (sp.hostname or "") in own_hostnames():
            return self.send_json(400, {"error": {"message":
                "refusing to use this server as its own upstream (infinite recursion)"}})
        try:
            req = urllib.request.Request(base.rstrip("/") + "/models",
                                         headers={"User-Agent": WEB_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read(256)
        except Exception as e:
            return self.send_json(400, {"error": {"message": "upstream unreachable: %s" % e}})
        global _backend_model
        _upstream["base"] = base
        _upstream["model"] = str(body.get("model") or "")
        if body.get("api_key"):
            _upstream["key"] = str(body["api_key"])
        _backend_model = None  # re-detect model list against the new upstream
        save_upstream_cfg()
        log("upstream set to %s (model=%s)" % (base, _upstream["model"] or "-"))
        return self.send_json(200, {"ok": True})

    def route_upstream_test(self):
        """POST /v1/upstream/test — ping a base with a 1-token completion."""
        body = self.parse_body_json() or {}
        base = norm_upstream_base(body.get("base") or "") or _upstream["base"]
        if not base:
            return self.send_json(400, {"error": {"message": "no base given and no upstream configured"}})
        key = (body.get("key") or "").strip() or _upstream["key"]
        model = (body.get("model") or "").strip() or _upstream["model"]
        probe = {"messages": [{"role": "user", "content": "ping"}],
                 "stream": False, "max_tokens": 1}
        if (body.get("model") or "").strip() or _upstream["model"]:
            probe["model"] = (body.get("model") or "").strip() or _upstream["model"]
        headers = {"Content-Type": "application/json", "User-Agent": WEB_AGENT}
        if key or _upstream["key"]:
            headers["Authorization"] = "Bearer " + (key or _upstream["key"])
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                     data=json.dumps(probe).encode(), headers=headers)
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp.read(4096)
            return self.send_json(200, {"ok": True,
                                        "latency_ms": int((time.monotonic() - t0) * 1000)})
        except urllib.error.HTTPError as e:
            msg = "HTTP %d" % e.code
            try:
                err_body = e.read(4096).decode("utf-8", "replace")
                msg = json.loads(err_body).get("error", {})
                msg = msg.get("message") if isinstance(msg, dict) else msg
                msg = msg or err_body
            except Exception:
                msg = err_body
            return self.send_json(200, {"ok": False, "error": str(msg)})
        except Exception as e:
            return self.send_json(200, {"ok": False, "error": str(e)})

    def route_agent(self):
        body = self.parse_body_json()
        if body is None:
            return self.send_json(400, {"error": {"message": "body must be a JSON object"}})
        handle_agent(self, body)

    # ── proxy ──

    def proxy(self, method):
        path = self.path
        body = self.read_body() if method in ("POST", "PUT", "PATCH") else b""
        # keep proxied chat requests inside the engine's context window: the
        # UI sends its whole session history every turn, which overflows a
        # small CTX and makes llama-server reject the task outright
        chat = method == "POST" and urllib.parse.urlsplit(path).path in (
            "/v1/chat/completions", "/v1/completions")
        obj = None
        rebody = False
        fixed_len = False
        if chat:
            try:
                obj = json.loads(body)
                msgs = obj.get("messages") if isinstance(obj, dict) else None
                if isinstance(msgs, list):
                    # text-only backend + vision sidecar: images ride the
                    # sidecar's understanding (no-op otherwise)
                    paired = pair_images(msgs)
                    if paired is not msgs:
                        obj["messages"] = paired
                        msgs = paired
                        rebody = True
                    r = obj.get("max_tokens")
                    reserve = r if isinstance(r, int) and not isinstance(r, bool) \
                        else min(1024, max(256, _backend_ctx // 8))
                    trimmed = compact_history(msgs, int(_backend_ctx * 0.92) - reserve)
                    if trimmed is not msgs:
                        obj["messages"] = trimmed
                        rebody = True
                    if rebody:
                        body = json.dumps(obj).encode()
                        fixed_len = True
            except Exception:
                obj = None
        for attempt in range(2):
            sp = active_backend()
            conn = backend_conn(900)
            try:
                headers = {}
                for key, val in self.headers.items():
                    if key.lower() not in HOP_BY_HOP and key.lower() != "host":
                        headers[key] = val
                headers["Host"] = "%s:%s" % (sp.hostname, sp.port or (443 if sp.scheme == "https" else 80))
                if _upstream["key"] and "authorization" not in {k.lower() for k in headers}:
                    headers["Authorization"] = "Bearer " + _upstream["key"]
                if fixed_len:
                    headers["Content-Length"] = str(len(body))
                conn.request(method, upstream_path(path), body=body or None, headers=headers)
                resp = conn.getresponse()
                if attempt == 0 and chat and obj is not None and resp.status != 200:
                    head = resp.read(2048)
                    if b"exceeds the available context size" in head:
                        # engine still says no: compact harder and retry once
                        obj["messages"] = compact_history(obj.get("messages") or [],
                                                           max(512, int(_backend_ctx * 0.46)))
                        body = json.dumps(obj).encode()
                        fixed_len = True
                        continue
                    self._relay(resp, head, None)
                    return
                tel = {} if (chat and isinstance(obj, dict) and obj.get("stream")) else None
                self._relay(resp, b"", tel)
                return
            except (BrokenPipeError, ConnectionResetError):
                return  # client hung up
            except Exception as e:
                log("proxy error %s %s: %s" % (method, path, e))
                return
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    def _relay(self, resp, head, tel=None):
        self.send_response(resp.status)
        for key, val in resp.getheaders():
            if key.lower() not in HOP_BY_HOP and key.lower() != "transfer-encoding":
                self.send_header(key, val)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        if head:
            self.wfile.write(head)
            self.wfile.flush()
        t0 = time.monotonic()
        t_first = t_last = None
        n_tok = 0
        buf = b""
        while True:
            try:
                chunk = resp.read1(16384)
            except AttributeError:
                chunk = resp.read(16384)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
            if tel is not None:
                now = time.monotonic()
                if t_first is None:
                    t_first = now
                t_last = time.monotonic()
                buf += chunk
                while b"\n\n" in buf:
                    frame, buf = buf.split(b"\n\n", 1)
                    for raw in frame.split(b"\n"):
                        if not raw.startswith(b"data:"):
                            continue
                        data = raw[5:].strip()
                        if not data or data == b"[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except Exception:
                            continue
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        d = choices[0].get("delta") or {}
                        if d.get("content") or d.get("reasoning_content") \
                                or d.get("tool_calls"):
                            n_tok += 1
        if tel is not None and t_first is not None:
            span = max(t_last - t_first, 1e-6)
            tel.update({"generated_tokens": n_tok,
                        "ttft_s": t_first - t0,
                        "decode_s": max(t_last - t_first, 1e-6),
                        "decode_tok_s": (n_tok - 1) / max(t_last - t_first, 1e-6)
                        if n_tok > 1 else float(n_tok)})
            record_request(tel)


def _port_holders(port):
    """Best-effort dump of whatever holds the port, for the bind-failure log."""
    lines = []
    queries = (["ss", "-ltnp", "sport = :%d" % port],
               ["ss", "-tanp", "( sport = :%d or dport = :%d )" % (port, port)])
    for args in queries:
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=5)
        except Exception:
            continue
        for line in (r.stdout or "").splitlines()[1:]:
            lines.append(line.strip())
    return lines


def main():
    load_upstream_cfg()
    if _upstream["base"]:
        log("active upstream from config: %s (model=%s)" % (_upstream["base"], _upstream["model"] or "-"))
    backend_ctx()  # learn the engine's real context window up front
    if not (UI_DIR / "index.html").is_file():
        log("WARNING: %s/index.html missing — serving nothing at /" % UI_DIR)
    server = None
    deadline = time.monotonic() + AGENT_BIND_RETRY_SECS
    attempt = 0
    while server is None:
        attempt += 1
        try:
            server = ThreadingHTTPServer((HOST, PORT), Handler)
        except OSError as e:
            if e.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise
            if attempt == 1 or attempt % 10 == 0:
                log("port %s:%d busy (%s) — retrying for up to %ds; holders: %s"
                    % (HOST, PORT, e, AGENT_BIND_RETRY_SECS,
                       " | ".join(_port_holders(PORT)) or "none visible"))
            time.sleep(1)
    server.daemon_threads = True
    log("agentd on http://%s:%d (backend %s, ui %s, workspace %s)%s"
        % (HOST, PORT, BACKEND_URL, UI_DIR, AGENT_WORKSPACE_DEFAULT,
           (" after %d bind retries" % (attempt - 1)) if attempt > 1 else ""))
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
