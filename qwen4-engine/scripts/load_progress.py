#!/usr/bin/env python3
"""Render llama-server model-load progress, seppia-style, on one terminal line.

Usage: load_progress.py <backend_port> <server_pid>

Subscribes to the server's /models/sse status stream (the same channel the
web UI uses: status_change events carrying {stages, current, value} while
loading) and prints one updated line until the server reports loaded, dies,
or we time out. Best-effort by design: if the stream is unavailable or goes
quiet, a /health probe decides whether the server is ready and the caller
falls back to plain log tailing either way.
"""
import json
import os
import sys
import time
import urllib.request

NO_EVENT_TIMEOUT = 150.0   # give up rendering if the stream goes silent
CONNECT_TIMEOUT = 20.0    # SSE endpoint must answer within this, else give up
MAX_RUN = 1800.0          # hard cap

port = int(sys.argv[1])
pid = int(sys.argv[2])
sse_url = "http://127.0.0.1:{}/models/sse".format(port)
health_url = "http://127.0.0.1:{}/health".format(port)
t0 = time.time()


def alive():
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def server_ready():
    try:
        resp = urllib.request.urlopen(health_url, timeout=3)
        code = resp.status
        resp.close()
        return code == 200
    except Exception:
        return False


def render(text, final=False):
    pad = " " * max(0, 78 - len(text))
    sys.stdout.write("\r  " + text + pad + ("\n" if final else ""))
    sys.stdout.flush()


def connect():
    deadline = time.time() + CONNECT_TIMEOUT
    while time.time() < deadline:
        if not alive() or server_ready():
            return None
        try:
            return urllib.request.urlopen(sse_url, timeout=5)
        except Exception:
            time.sleep(0.5)
    return None


def main():
    # local to main: the loop below assigns it, so a module-level name would be
    # an UnboundLocalError on the first read (before any SSE event arrives)
    t_last_event = time.time()
    conn = connect()
    if conn is None:
        return
    while True:
        if time.time() - t0 > MAX_RUN or time.time() - t_last_event > NO_EVENT_TIMEOUT:
            break
        if not alive():
            break
        try:
            raw = conn.readline()
        except Exception:
            raw = b""
        if not raw:
            # stream quiet: maybe we missed the loaded event
            if server_ready():
                render("loaded in {:.1f}s".format(time.time() - t0), final=True)
                break
            try:
                conn.close()
            except Exception:
                pass
            conn = connect()
            if conn is None:
                break
            t_last_event = time.time()
            continue
        text = raw.decode("utf-8", "replace").strip()
        if not text.startswith("data:"):
            continue
        try:
            msg = json.loads(text[5:].strip())
        except Exception:
            continue
        t_last_event = time.time()
        # the envelope may wrap the payload under "data"; look in both
        status = msg.get("status")
        prog = msg.get("progress")
        inner = msg.get("data")
        if isinstance(inner, dict):
            if not status:
                status = inner.get("status")
            if not isinstance(prog, dict) and isinstance(inner.get("progress"), dict):
                prog = inner["progress"]
        if not isinstance(prog, dict):
            prog = {}
        if status == "loading":
            cur = prog.get("current", "?")
            val = prog.get("value")
            if isinstance(val, (int, float)):
                pct = "{:3.0f}%".format(val * 100)
            else:
                pct = " --%"
            render("loading {} {} - {:.1f}s".format(cur, pct, time.time() - t0))
        elif status == "loaded":
            render("loaded in {:.1f}s".format(time.time() - t0), final=True)
            break
        elif status in ("unloaded", "error", "sleeping"):
            render("server status: {}".format(status), final=True)
            break
    try:
        conn.close()
    except Exception:
        pass


main()