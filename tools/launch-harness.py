#!/usr/bin/env python3
"""Launch sophia-harness with the shared-viewing browser workflow.

Standing rule (owner, 2026-12-28): browser work is watched together — the
owner sees the window on the desktop while the agent drives it. This launcher
guarantees that survives harness restarts:

  * SOPHIA_BROWSER_HEADLESS=0  — the harness browser tool opens a VISIBLE
    Chromium window instead of a headless one.
  * DISPLAY / WAYLAND_DISPLAY / XDG_RUNTIME_DIR — inherited from this shell
    when present, so the headed window lands on the owner's session.
  * Environment snapshot — /tmp/opencode/harness.env.bin when it exists (the
    production env captured from the original harness process); otherwise the
    process environment, and the harness reads .env itself at runtime.

Usage:  python3 tools/launch-harness.py     (from the repo root)
        nohup python3 tools/launch-harness.py >> logs/proxy.2020.log 2>&1 &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT = "/tmp/opencode/harness.env.bin"
BINARY = os.path.expanduser("~/.local/bin/sophia-harness")

env = {}
if os.path.exists(SNAPSHOT):
    with open(SNAPSHOT, "rb") as f:
        data = f.read().decode("utf-8", "surrogateescape")
    for kv in data.split("\0"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
else:
    env.update(os.environ)

# Shared-viewing workflow: headed browser, on the owner's display.
env["SOPHIA_BROWSER_HEADLESS"] = "0"
env.setdefault("DISPLAY", os.environ.get("DISPLAY", ":0"))
env.setdefault("WAYLAND_DISPLAY", os.environ.get("WAYLAND_DISPLAY", "wayland-1"))
env.setdefault("XDG_RUNTIME_DIR", os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))

os.chdir(REPO)
args = [BINARY, "--host", "0.0.0.0", "--port", "2020", "--upstream", "http://127.0.0.1:8003/v1"]
if len(sys.argv) > 1:
    args = [BINARY] + sys.argv[1:]
os.execve(BINARY, args, env)