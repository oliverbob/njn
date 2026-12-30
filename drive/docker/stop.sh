#!/bin/sh
# Stop the portable rootless Docker daemon started by start.sh.
# Profile: first arg, or SOPHIA_DOCKER_PROFILE (default production).
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
PROFILE="${1:-${SOPHIA_DOCKER_PROFILE:-production}}"
XDG_RUNTIME_DIR="$DIR/runtime/$PROFILE"

PIDFILE="$XDG_RUNTIME_DIR/dockerd.pid"
if [ -f "$PIDFILE" ]; then
    PID=$(cat "$PIDFILE")
    kill "$PID" 2>/dev/null || true
    rm -f "$PIDFILE"
fi

# Clean up leftovers tied to this profile's runtime dir
# (rootlesskit/dockerd/containerd/slirp4netns children).
sleep 1
for p in $(pgrep -u "$(id -u)" -x dockerd containerd rootlesskit slirp4netns 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"; then
        kill "$p" 2>/dev/null || true
    fi
done

sleep 1
# Drop the socket only if no daemon still owns this profile's runtime dir
alive=0
for p in $(pgrep -u "$(id -u)" -x dockerd 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"; then
        alive=1
        break
    fi
done
[ "$alive" = 0 ] && rm -f "$XDG_RUNTIME_DIR/docker.sock"

echo "stopped ($PROFILE)"