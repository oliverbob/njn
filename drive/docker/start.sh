#!/bin/sh
# Start the portable rootless Docker daemon for this directory.
# Data lives in ./state, socket + runtime state in ./runtime.
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)

export XDG_RUNTIME_DIR="$DIR/runtime"
export XDG_DATA_HOME="$DIR/state"
export DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR="$XDG_RUNTIME_DIR/rootlesskit"
export PATH="$DIR/bin:$PATH"

mkdir -p "$XDG_RUNTIME_DIR" "$XDG_DATA_HOME"
chmod 700 "$XDG_RUNTIME_DIR"

if [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
    echo "dockerd already running (socket exists): $XDG_RUNTIME_DIR/docker.sock" >&2
    exit 1
fi

nohup "$DIR/bin/dockerd-rootless.sh" >"$XDG_RUNTIME_DIR/dockerd.log" 2>&1 &
echo $! > "$XDG_RUNTIME_DIR/dockerd.pid"

# Wait for the socket to appear (max ~30s)
i=0
while [ $i -lt 60 ]; do
    if [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
        echo "dockerd is up: $XDG_RUNTIME_DIR/docker.sock (pid $(cat "$XDG_RUNTIME_DIR/dockerd.pid"))"
        echo "log: $XDG_RUNTIME_DIR/dockerd.log"
        exit 0
    fi
    sleep 0.5
    i=$((i + 1))
done

echo "dockerd did not come up in time; see log:" >&2
tail -20 "$XDG_RUNTIME_DIR/dockerd.log" >&2 || true
exit 1