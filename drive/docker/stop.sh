#!/bin/sh
# Stop the portable rootless Docker daemon started by start.sh.
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
XDG_RUNTIME_DIR="$DIR/runtime"

PIDFILE="$XDG_RUNTIME_DIR/dockerd.pid"
if [ -f "$PIDFILE" ]; then
    PID=$(cat "$PIDFILE")
    kill "$PID" 2>/dev/null || true
    rm -f "$PIDFILE"
fi

# Give it a moment, then clean up any leftover processes tied to this runtime dir
# (rootlesskit/dockerd/containerd/slirp4netns children).
sleep 1
for p in $(pgrep -u "$(id -u)" -x dockerd containerd rootlesskit slirp4netns 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"; then
        kill "$p" 2>/dev/null || true
    fi
done

# Final cleanup of the socket file if the daemon is gone
sleep 1
if ! pgrep -u "$(id -u)" -x dockerd >/dev/null 2>&1 || \
   ! tr '\0' '\n' < "/proc/$(pgrep -u "$(id -u)" -x dockerd | head -1)/environ" 2>/dev/null | grep -qx "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"; then
    rm -f "$XDG_RUNTIME_DIR/docker.sock"
fi

echo "stopped"